#!/usr/bin/env python3
"""Evaluate a trained InMoov PPO policy and optionally record an MP4 rollout."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.inmoov_reach_env import InMoovReachEnv


class _VideoCaptureWrapper(gym.Wrapper):
    """Capture RGB frames before DummyVecEnv auto-resets on episode end."""

    def __init__(self, env: gym.Env, frames: list[np.ndarray]) -> None:
        super().__init__(env)
        self._frames = frames
        self.recording = False

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if self.recording:
            frame = self.env.render()
            if frame is not None:
                self._frames.append(frame)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.recording:
            frame = self.env.render()
            if frame is not None:
                self._frames.append(frame)
            if terminated or truncated:
                self.recording = False
        return obs, reward, terminated, truncated, info


def _resolve_vecnorm_path(arm: str, model_path: Path, vecnorm_arg: Path | None) -> Path:
    if vecnorm_arg is not None:
        return vecnorm_arg
    vec_name = f"ppo_inmoov_{arm}_vecnormalize.pkl"
    resolved_model = model_path.resolve()
    candidates = [
        resolved_model.parent / vec_name,
        resolved_model.parent.parent / vec_name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained InMoov PPO policy.")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--vecnorm", type=Path, default=None)
    parser.add_argument("--arm", choices=["right", "left"], default="right")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--video", type=Path, default=None, help="Optional output .mp4 path")
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes must be >= 1")

    model_path = (
        args.model
        if args.model is not None
        else ROOT / "checkpoints" / f"ppo_inmoov_{args.arm}_final.zip"
    )
    if args.vecnorm is not None and not args.vecnorm.exists():
        raise FileNotFoundError(
            f"VecNormalize stats file not found for arm '{args.arm}': {args.vecnorm}"
        )
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    vecnorm_path = _resolve_vecnorm_path(args.arm, model_path, args.vecnorm)
    if not vecnorm_path.exists():
        raise FileNotFoundError(
            f"VecNormalize stats file not found for arm '{args.arm}': {vecnorm_path}"
        )

    render_mode = "rgb_array" if args.video is not None else None
    frames: list[np.ndarray] = []
    raw_env = InMoovReachEnv(arm=args.arm, render_mode=render_mode)
    capture_env = _VideoCaptureWrapper(raw_env, frames) if args.video is not None else raw_env
    vec_env = DummyVecEnv([lambda: capture_env])
    vec_env = VecNormalize.load(str(vecnorm_path), vec_env)
    vec_env.training = False
    vec_env.norm_reward = False

    model = PPO.load(str(model_path), device="cpu")

    successes: list[bool] = []
    final_dists: list[float] = []
    ep_rewards: list[float] = []
    ep_lengths: list[int] = []

    for ep in range(args.episodes):
        if isinstance(capture_env, _VideoCaptureWrapper) and ep == 0:
            capture_env.recording = True
        obs = vec_env.reset()
        done = False
        ep_reward = 0.0
        ep_length = 0
        last_info: dict = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = vec_env.step(action)
            ep_reward += float(rewards[0])
            ep_length += 1
            done = bool(dones[0])
            last_info = infos[0]

        ep_rewards.append(ep_reward)
        ep_lengths.append(ep_length)
        successes.append(bool(last_info.get("is_success", False)))
        final_dists.append(float(last_info.get("distance", np.nan)))

    print(f"Evaluated {args.episodes} episodes ({args.arm} arm):")
    print(f"  Success rate: {100.0 * np.mean(successes):.1f}% ({sum(successes)}/{args.episodes})")
    print(
        f"  Mean final distance: {np.mean(final_dists):.4f} +/- {np.std(final_dists):.4f} m "
        f"(min={np.min(final_dists):.4f}, max={np.max(final_dists):.4f})"
    )
    print(
        f"  Mean episode reward: {np.mean(ep_rewards):.2f} +/- {np.std(ep_rewards):.2f} "
        f"(min={np.min(ep_rewards):.2f}, max={np.max(ep_rewards):.2f})"
    )
    print(
        f"  Mean episode length: {np.mean(ep_lengths):.1f} +/- {np.std(ep_lengths):.1f} "
        f"(min={np.min(ep_lengths)}, max={np.max(ep_lengths)})"
    )

    if args.video is not None and frames:
        args.video.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(args.video), frames, fps=25)
        print(f"Saved rollout video to {args.video} ({len(frames)} frames)")

    vec_env.close()


if __name__ == "__main__":
    main()
