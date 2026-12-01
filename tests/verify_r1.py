#!/usr/bin/env python3
"""Standalone R1 verification suite for InMoov MuJoCo RL (no pytest/cv2 required)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import warnings

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.inmoov_reach_env import ARM_CONFIGS, InMoovReachEnv
from scripts.eval_policy import _resolve_vecnorm_path

MODEL_PATH = ROOT / "models" / "inmoov_reach.xml"


def _clamp_ctrl_all(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    if model.nu > 0:
        limited = model.actuator_ctrllimited.astype(bool)
        data.ctrl[limited] = np.clip(
            data.ctrl[limited],
            model.actuator_ctrlrange[limited, 0],
            model.actuator_ctrlrange[limited, 1],
        )


def test_mjcf_model() -> None:
    print("[1/4] Testing MJCF model, actuators, masses, non-arm joints, and cameras...")
    assert MODEL_PATH.exists(), f"Missing MJCF model: {MODEL_PATH}"
    m = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    d = mujoco.MjData(m)

    assert (m.nq, m.nv, m.nu) == (53, 53, 10), f"Unexpected dims: {(m.nq, m.nv, m.nu)}"

    arm_joint_names = ARM_CONFIGS["right"]["joints"] + ARM_CONFIGS["left"]["joints"]
    arm_joint_set = set(arm_joint_names)

    for jname in arm_joint_names:
        jid = m.joint(jname).id
        assert jid >= 0, f"Missing joint {jname}"
        act_id = m.actuator(f"act_{jname}").id
        assert act_id >= 0, f"Missing actuator act_{jname}"
        assert m.actuator_biastype[act_id] == int(mujoco.mjtBias.mjBIAS_AFFINE), (
            f"act_{jname} biastype={m.actuator_biastype[act_id]} != mjBIAS_AFFINE"
        )
        assert np.isclose(m.actuator_gainprm[act_id, 0], 200.0), (
            f"act_{jname} gainprm[0]={m.actuator_gainprm[act_id, 0]}"
        )
        assert np.isclose(m.actuator_biasprm[act_id, 1], -200.0), (
            f"act_{jname} biasprm[1]={m.actuator_biasprm[act_id, 1]}"
        )
        assert np.isclose(m.actuator_biasprm[act_id, 2], -20.0), (
            f"act_{jname} biasprm[2]={m.actuator_biasprm[act_id, 2]}"
        )
        assert m.actuator_ctrllimited[act_id] == 1, f"act_{jname} not ctrllimited"

    assert m.site("r_hand_site").id >= 0
    assert m.site("l_hand_site").id >= 0
    assert m.body("target_marker").mocapid[0] >= 0

    total_mass = float(m.body_mass.sum())
    torso_mass = float(m.body("torso_link").mass[0])
    assert 10.0 < total_mass < 11.5, f"Unexpected total mass: {total_mass:.4f} kg"
    assert 0.1 < torso_mass < 20.0, f"Unexpected torso mass: {torso_mass:.4f} kg"

    non_arm_qadrs: list[tuple[str, int]] = []
    for jid in range(m.njnt):
        jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if jname in arm_joint_set:
            continue
        non_arm_qadrs.append((jname, int(m.jnt_qposadr[jid])))
        dof_id = int(m.jnt_dofadr[jid])
        assert m.jnt_stiffness[jid] >= 5000.0, f"Non-arm joint {jname} stiffness={m.jnt_stiffness[jid]}"
        assert m.dof_damping[dof_id] >= 150.0, f"Non-arm joint {jname} damping={m.dof_damping[dof_id]}"
    assert len(non_arm_qadrs) == 43, f"Expected 43 non-arm joints, got {len(non_arm_qadrs)}"

    # 1000-step gravity settling test across all 43 non-arm joints
    mujoco.mj_resetData(m, d)
    _clamp_ctrl_all(m, d)
    max_non_arm_grav = 0.0
    max_non_arm_name = ""
    for _ in range(1000):
        mujoco.mj_step(m, d)
        for jname, qadr in non_arm_qadrs:
            val = abs(float(d.qpos[qadr]))
            if val > max_non_arm_grav:
                max_non_arm_grav = val
                max_non_arm_name = jname
    assert np.all(np.isfinite(d.qpos)), "Non-finite qpos under gravity"
    assert np.all(np.isfinite(d.qvel)), "Non-finite qvel under gravity"
    assert max_non_arm_grav < 0.02, (
        f"Non-arm joint {max_non_arm_name} drifted to {max_non_arm_grav:.5f} rad under 1000-step gravity"
    )

    cam_r = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "front_right")
    cam_l = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "front_left")
    assert cam_r >= 0, "Missing camera front_right"
    assert cam_l >= 0, "Missing camera front_left"

    print(
        f"  PASS: total_mass={total_mass:.4f} kg, torso_mass={torso_mass:.4f} kg, "
        f"non_arm_stiffened={len(non_arm_qadrs)}, 1000-step gravity max|non_arm|={max_non_arm_grav:.5f} rad "
        f"({max_non_arm_name}), cameras=(front_right:{cam_r}, front_left:{cam_l})"
    )


def test_oracle_fk_reaching() -> None:
    print("[2/4] Testing Oracle FK reaching & non-arm rigidity (0.1..0.9, full [0,1], corners, rapid-reversal)...")
    m = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    d = mujoco.MjData(m)
    rng = np.random.default_rng(123)

    arm_joint_set = set(ARM_CONFIGS["right"]["joints"] + ARM_CONFIGS["left"]["joints"])
    non_arm_qadrs = [
        (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid), int(m.jnt_qposadr[jid]))
        for jid in range(m.njnt)
        if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid) not in arm_joint_set
    ]
    assert len(non_arm_qadrs) == 43

    def _run_reach_trials(arm: str, targets: list[np.ndarray], label: str) -> None:
        cfg = ARM_CONFIGS[arm]
        jnames = cfg["joints"]
        qids = [int(m.jnt_qposadr[m.joint(n).id]) for n in jnames]
        aids = [m.actuator(f"act_{n}").id for n in jnames]
        sid = m.site(cfg["site"]).id
        low = m.jnt_range[[m.joint(n).id for n in jnames], 0]
        high = m.jnt_range[[m.joint(n).id for n in jnames], 1]

        errs: list[float] = []
        max_non_arm = 0.0
        max_non_arm_name = ""
        for q_targ in targets:
            mujoco.mj_resetData(m, d)
            d.qpos[qids] = q_targ
            mujoco.mj_kinematics(m, d)
            target_pos = d.site_xpos[sid].copy()

            mujoco.mj_resetData(m, d)
            _clamp_ctrl_all(m, d)
            d.qpos[qids] = np.clip(rng.uniform(-0.15, 0.15, size=len(jnames)), low, high)
            d.ctrl[aids] = q_targ
            for _ in range(120 * 8):
                mujoco.mj_step(m, d)
                for jname, qadr in non_arm_qadrs:
                    val = abs(float(d.qpos[qadr]))
                    if val > max_non_arm:
                        max_non_arm = val
                        max_non_arm_name = jname

            err = float(np.linalg.norm(target_pos - d.site_xpos[sid]))
            errs.append(err)

        assert np.all(np.isfinite(errs)), f"Non-finite FK errors on {arm} arm ({label})"
        mean_err = float(np.mean(errs))
        max_err = float(np.max(errs))
        print(
            f"  {arm:>5s} arm [{label:>10s}] ({len(targets):2d} trials): "
            f"mean={mean_err:.4f} m, max={max_err:.4f} m, "
            f"max|non_arm|={max_non_arm:.5f} rad ({max_non_arm_name})"
        )
        assert mean_err < 0.035, f"{arm} {label} mean FK error {mean_err:.4f} >= 0.035 m"
        assert max_err < 0.035, f"{arm} {label} max FK error {max_err:.4f} >= 0.035 m"
        assert max_non_arm < 0.02, (
            f"{arm} {label} non-arm deflection {max_non_arm:.5f} ({max_non_arm_name}) >= 0.02 rad"
        )

    for arm in ("right", "left"):
        jnames = ARM_CONFIGS[arm]["joints"]
        low = m.jnt_range[[m.joint(n).id for n in jnames], 0]
        high = m.jnt_range[[m.joint(n).id for n in jnames], 1]

        t_inner = [rng.uniform(low + 0.1 * (high - low), high - 0.1 * (high - low)) for _ in range(15)]
        t_full = [rng.uniform(low, high) for _ in range(20)]
        t_corners = [
            np.where(np.array([(c >> k) & 1 for k in range(len(jnames))], dtype=bool), high, low)
            for c in (0, 31, 10, 21, 15, 16, 5, 26)
        ]

        _run_reach_trials(arm, t_inner, "0.1..0.9")
        _run_reach_trials(arm, t_full, "full [0,1]")
        _run_reach_trials(arm, t_corners, "corners")

    # Rapid-reversal stress test: both arms alternating low <-> high across 6x100 steps
    r_jnames = ARM_CONFIGS["right"]["joints"]
    l_jnames = ARM_CONFIGS["left"]["joints"]
    all_aids = [m.actuator(f"act_{n}").id for n in (r_jnames + l_jnames)]
    all_low = m.jnt_range[[m.joint(n).id for n in (r_jnames + l_jnames)], 0]
    all_high = m.jnt_range[[m.joint(n).id for n in (r_jnames + l_jnames)], 1]

    mujoco.mj_resetData(m, d)
    _clamp_ctrl_all(m, d)
    max_rev_non_arm = 0.0
    max_rev_name = ""
    for cycle in range(6):
        d.ctrl[all_aids] = all_high if (cycle % 2 == 0) else all_low
        for _ in range(100):
            mujoco.mj_step(m, d)
            for jname, qadr in non_arm_qadrs:
                val = abs(float(d.qpos[qadr]))
                if val > max_rev_non_arm:
                    max_rev_non_arm = val
                    max_rev_name = jname
    assert np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))
    print(f"  Rapid-reversal (both arms, 6x100 steps): max|non_arm|={max_rev_non_arm:.5f} rad ({max_rev_name})")
    assert max_rev_non_arm < 0.02, (
        f"Rapid-reversal non-arm deflection {max_rev_non_arm:.5f} ({max_rev_name}) >= 0.02 rad"
    )


def test_inmoov_reach_env() -> None:
    print("[3/4] Testing InMoovReachEnv (check_env, ctrl clamping, 120-step rollout, rgb_array)...")
    for arm in ("right", "left"):
        chk_env = InMoovReachEnv(arm=arm)
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r".*Box observation space minimum and maximum values.*",
                    category=UserWarning,
                )
                check_env(chk_env, skip_render_check=True)
        finally:
            chk_env.close()

        env = InMoovReachEnv(arm=arm, render_mode="rgb_array")
        try:
            assert env.camera_name == f"front_{arm}", f"Expected camera front_{arm}, got {env.camera_name}"
            limited_jnts = np.flatnonzero(env.model.jnt_limited)
            arm_joint_set = set(ARM_CONFIGS["right"]["joints"] + ARM_CONFIGS["left"]["joints"])
            non_arm_qadrs = [
                (mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_JOINT, jid), int(env.model.jnt_qposadr[jid]))
                for jid in range(env.model.njnt)
                if mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_JOINT, jid) not in arm_joint_set
            ]

            def _assert_limited_qpos_in_range(tol: float, ctx: str) -> None:
                for jid in limited_jnts:
                    jname = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_JOINT, int(jid))
                    qadr = int(env.model.jnt_qposadr[jid])
                    qval = float(env.data.qpos[qadr])
                    lo, hi = env.model.jnt_range[jid]
                    assert lo - tol <= qval <= hi + tol, (
                        f"{arm} env {ctx} joint {jname} qpos={qval:.6f} outside [{lo:.6f}, {hi:.6f}] (tol={tol})"
                    )

            obs, info = env.reset(seed=42)
            assert obs.shape == (19,) and obs.dtype == np.float32
            assert np.all(np.isfinite(obs))
            assert "distance" in info and isinstance(info["distance"], float) and np.isfinite(info["distance"])
            assert np.allclose(env.data.qpos[env.qpos_ids], env._ctrl_target, atol=1e-9), (
                f"{arm} env active arm qpos != _ctrl_target (q_init altered unexpectedly)"
            )
            _assert_limited_qpos_in_range(1e-9, "reset(seed=42)")

            # Verify ALL actuator controls (including inactive arm) are clamped inside ctrlrange
            for i in range(env.model.nu):
                if env.model.actuator_ctrllimited[i]:
                    lo, hi = env.model.actuator_ctrlrange[i]
                    assert lo - 1e-6 <= env.data.ctrl[i] <= hi + 1e-6, (
                        f"{arm} env actuator {i} ctrl={env.data.ctrl[i]} outside [{lo}, {hi}]"
                    )

            env.action_space.seed(42)
            for step_idx in range(120):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                assert obs.shape == (19,) and obs.dtype == np.float32
                assert np.all(np.isfinite(obs))
                assert isinstance(reward, float) and np.isfinite(reward)
                assert isinstance(info["distance"], float) and np.isfinite(info["distance"])
                assert isinstance(info["is_success"], bool)
                assert terminated is False
                assert truncated == (step_idx == 119)
                _assert_limited_qpos_in_range(5e-3, f"random step={step_idx}")
                for jname, qadr in non_arm_qadrs:
                    assert abs(float(env.data.qpos[qadr])) < 0.02, (
                        f"{arm} env random step={step_idx} {jname}={env.data.qpos[qadr]:.5f}"
                    )

            # Second rollout with alternating boundary actions (+1 / -1)
            env.reset(seed=777)
            _assert_limited_qpos_in_range(1e-9, "reset(seed=777)")
            for step_idx in range(120):
                action = np.full(5, 1.0 if (step_idx % 2 == 0) else -1.0, dtype=np.float32)
                obs, reward, terminated, truncated, info = env.step(action)
                assert np.all(np.isfinite(obs)) and np.isfinite(reward)
                _assert_limited_qpos_in_range(5e-3, f"boundary step={step_idx}")
                for jname, qadr in non_arm_qadrs:
                    assert abs(float(env.data.qpos[qadr])) < 0.02, (
                        f"{arm} env boundary step={step_idx} {jname}={env.data.qpos[qadr]:.5f}"
                    )

            frame = env.render()
            assert isinstance(frame, np.ndarray)
            assert frame.shape == (480, 640, 3) and frame.dtype == np.uint8
            assert float(frame.std()) > 1.0 and int(frame.max()) > int(frame.min()), "Blank rendered frame"
            print(
                f"  {arm:>5s} env PASS: cam={env.camera_name}, frame={frame.shape} {frame.dtype} "
                f"std={float(frame.std()):.2f}"
            )
        finally:
            env.close()


def test_eval_policy_cli_resolution() -> None:
    print("[4/4] Testing eval_policy.py CLI arm resolution & explicit missing-vecnorm failure...")
    py = sys.executable
    eval_script = str(ROOT / "scripts" / "eval_policy.py")

    with tempfile.TemporaryDirectory(prefix="verify_r1_eval_") as tmp:
        tmp_dir = Path(tmp)
        dummy_model = tmp_dir / "ppo_inmoov_right_final.zip"
        src_model = ROOT / "checkpoints" / "ppo_inmoov_right_final.zip"
        if src_model.exists():
            shutil.copy2(src_model, dummy_model)
        else:
            dummy_model.write_bytes(b"placeholder")
        # Place ONLY right vecnorm in tmp_dir so we verify --arm left NEVER falls back to right!
        (tmp_dir / "ppo_inmoov_right_vecnormalize.pkl").write_bytes(b"placeholder")

        # Check A: Explicit missing --vecnorm fails non-zero and cites the missing path
        missing_vec = tmp_dir / "missing_vecnorm.pkl"
        res_a = subprocess.run(
            [py, eval_script, "--arm", "right", "--model", str(dummy_model), "--vecnorm", str(missing_vec), "--episodes", "1"],
            capture_output=True,
            text=True,
        )
        out_a = res_a.stdout + res_a.stderr
        assert res_a.returncode != 0, "Expected non-zero exit for missing explicit --vecnorm"
        assert "missing_vecnorm.pkl" in out_a, f"Missing vecnorm path not reported in error:\n{out_a}"

        # Check B1: --arm left with --model in tmp_dir (omitting --vecnorm) must NOT load right vecnorm
        res_b1 = subprocess.run(
            [py, eval_script, "--arm", "left", "--model", str(dummy_model), "--episodes", "1"],
            capture_output=True,
            text=True,
        )
        out_b1 = res_b1.stdout + res_b1.stderr
        assert res_b1.returncode != 0, "Expected non-zero exit when left vecnorm is missing"
        assert "ppo_inmoov_left_vecnormalize.pkl" in out_b1, f"Expected left vecnorm error, got:\n{out_b1}"
        assert "ppo_inmoov_right_vecnormalize.pkl" not in out_b1, (
            f"Left arm leaked right vecnorm in output:\n{out_b1}"
        )

        # Check B2: Direct unit test of _resolve_vecnorm_path for grandparent discovery & arm isolation
        best_dir = tmp_dir / "ppo_inmoov_left_best"
        best_dir.mkdir()
        best_model = best_dir / "best_model.zip"
        best_model.write_bytes(b"placeholder")
        left_vec = tmp_dir / "ppo_inmoov_left_vecnormalize.pkl"
        left_vec.write_bytes(b"placeholder")
        resolved_left = _resolve_vecnorm_path("left", best_model, None)
        assert resolved_left == left_vec.resolve(), f"Expected {left_vec.resolve()}, got {resolved_left}"

    # Check C: If repo checkpoints lack left vecnorm, verify bare `--arm left --episodes 1` fails cleanly
    if not (ROOT / "checkpoints" / "ppo_inmoov_left_vecnormalize.pkl").exists():
        res_c = subprocess.run(
            [py, eval_script, "--arm", "left", "--episodes", "1"],
            capture_output=True,
            text=True,
        )
        out_c = res_c.stdout + res_c.stderr
        assert res_c.returncode != 0
        assert "ppo_inmoov_left" in out_c, f"Expected ppo_inmoov_left in error:\n{out_c}"
        assert "ppo_inmoov_right" not in out_c, f"Unexpected ppo_inmoov_right fallback:\n{out_c}"

    print("  PASS: CLI missing-vecnorm error and arm-isolated vecnorm resolution verified.")


def main() -> None:
    if os.environ.get("MUJOCO_GL") == "osmesa":
        raise RuntimeError("MUJOCO_GL=osmesa is unsupported; unset it or use MUJOCO_GL=egl.")
    test_mjcf_model()
    test_oracle_fk_reaching()
    test_inmoov_reach_env()
    test_eval_policy_cli_resolution()
    print("ALL R1 VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
