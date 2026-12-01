#!/usr/bin/env python3
"""Train a PPO policy for InMoov arm reaching in MuJoCo (CPU-optimized)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

# Prevent BLAS/OpenMP thread oversubscription across SubprocVecEnv workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from envs.inmoov_reach_env import InMoovReachEnv


def make_env(arm: str, rank: int, seed: int):
    def _init():
        torch.set_num_threads(1)
        env = InMoovReachEnv(arm=arm)
        env.reset(seed=seed + rank)
        return Monitor(env)

    return _init


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on InMoovReachEnv.")
    parser.add_argument("--arm", choices=["right", "left"], default="right")
    parser.add_argument("--n-envs", type=int, default=8, help="Parallel environments (match CPU threads)")
    parser.add_argument("--total-timesteps", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--log-dir", type=Path, default=ROOT / "logs")
    args = parser.parse_args()

    args.save_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(min(4, os.cpu_count() or 4))

    env_fns = [make_env(args.arm, i, args.seed) for i in range(args.n_envs)]
    vec_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    train_env = VecNormalize(vec_cls(env_fns), norm_obs=True, norm_reward=True, clip_obs=10.0)

    eval_env = VecNormalize(
        DummyVecEnv([make_env(args.arm, 100, args.seed)]),
        norm_obs=True,
        norm_reward=False,
        training=False,
    )

    n_steps = 256
    batch_size = min(256, args.n_envs * n_steps)

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
        tensorboard_log=str(args.log_dir),
        device="cpu",
        verbose=1,
        seed=args.seed,
    )

    run_name = f"ppo_inmoov_{args.arm}"
    callbacks = [
        CheckpointCallback(
            save_freq=max(5_000 // args.n_envs, 1),
            save_path=str(args.save_dir),
            name_prefix=run_name,
        ),
        EvalCallback(
            eval_env,
            best_model_save_path=str(args.save_dir / f"{run_name}_best"),
            log_path=str(args.log_dir / run_name),
            eval_freq=max(10_000 // args.n_envs, 1),
            n_eval_episodes=5,
            deterministic=True,
        ),
    ]

    try:
        model.learn(total_timesteps=args.total_timesteps, callback=callbacks, tb_log_name=run_name)
    finally:
        model_path = args.save_dir / f"{run_name}_final"
        vec_path = args.save_dir / f"{run_name}_vecnormalize.pkl"
        model.save(str(model_path))
        train_env.save(str(vec_path))
        train_env.close()
        eval_env.close()
        print(f"Saved final model to {model_path}.zip and VecNormalize to {vec_path}")


if __name__ == "__main__":
    main()
