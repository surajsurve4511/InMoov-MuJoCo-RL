"""Tier 1 E2E Tests: Feature Coverage (40 tests — 5 per Feature F1–F8)."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

from tests.e2e.helpers import (
    ALL_ARM_JOINTS,
    ARM_JOINTS,
    DEFAULT_XML,
    E2ETestCase,
    ROOT,
    check_model_weights_finite,
    e2e_meta,
    ensure_repo_on_syspath,
    get_shared_smoke_training,
    parse_eval_stdout,
    probe_video,
    read_tb_scalars,
    run_python_code,
    run_script,
)


class TestTier1Features(E2ETestCase):
    """40 category-partition feature tests covering F1–F8 (5 each)."""

    # =========================================================================
    # Feature 1: MJCF Physics & Model Generation (F1)
    # =========================================================================

    @e2e_meta(test_id="T1-F1-01", tier=1, features=(1,), requires="m1")
    def test_t1_f1_01_build_mjcf_cli_generates_valid_xml(self) -> None:
        import mujoco

        tmp = self.make_temp_dir("t1_f1_01_")
        out_xml = tmp / "reach_test.xml"
        proc = run_script("scripts/build_mjcf.py", ["--out", str(out_xml)], timeout=120)
        self.assertEqual(
            proc.returncode,
            0,
            f"build_mjcf.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertTrue(out_xml.exists() and out_xml.stat().st_size > 1000)
        model = mujoco.MjModel.from_xml_path(str(out_xml))
        data = mujoco.MjData(model)
        mujoco.mj_step(model, data)
        self.assertEqual(model.nu, 10)

    @e2e_meta(test_id="T1-F1-02", tier=1, features=(1,), requires="m1")
    def test_t1_f1_02_mjcf_contract_joints_actuators_sites_camera(self) -> None:
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML))
        for jname in ALL_ARM_JOINTS:
            self.assertGreaterEqual(model.joint(jname).id, 0, f"Missing joint {jname}")
            self.assertGreaterEqual(
                model.actuator(f"act_{jname}").id, 0, f"Missing actuator act_{jname}"
            )
        for sname in ("r_hand_site", "l_hand_site"):
            self.assertGreaterEqual(model.site(sname).id, 0, f"Missing site {sname}")
        target_id = model.body("target_marker").id
        self.assertGreaterEqual(model.body_mocapid[target_id], 0)
        self.assertGreaterEqual(model.camera("front_right").id, 0)

    @e2e_meta(test_id="T1-F1-03", tier=1, features=(1,), requires="m1")
    def test_t1_f1_03_mjcf_actuators_affine_pd_gains(self) -> None:
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML))
        self.assertEqual(model.nu, 10)
        for jname in ALL_ARM_JOINTS:
            aid = model.actuator(f"act_{jname}").id
            self.assertEqual(
                int(model.actuator_biastype[aid]),
                int(mujoco.mjtBias.mjBIAS_AFFINE),
                f"Actuator act_{jname} biastype must be mjBIAS_AFFINE",
            )
            self.assertGreater(float(model.actuator_gainprm[aid, 0]), 0.0)
            self.assertLess(float(model.actuator_biasprm[aid, 1]), 0.0)
            self.assertLess(float(model.actuator_biasprm[aid, 2]), 0.0)

    @e2e_meta(test_id="T1-F1-04", tier=1, features=(1,), requires="m1")
    def test_t1_f1_04_mjcf_realistic_mass_and_nonarm_stiffness(self) -> None:
        import mujoco
        import numpy as np

        model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML))
        total_mass = float(np.sum(model.body_mass))
        self.assertGreater(total_mass, 1.0, f"Total mass too low: {total_mass}")
        self.assertLess(total_mass, 50.0, f"Total mass unphysical (~1000x?): {total_mass}")

        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        arm_set = set(ALL_ARM_JOINTS)
        nonarm_qpos_ids = [
            int(model.jnt_qposadr[j])
            for j in range(model.njnt)
            if model.joint(j).name not in arm_set
        ]
        for _ in range(200):
            mujoco.mj_step(model, data)
        max_nonarm = float(np.max(np.abs(data.qpos[nonarm_qpos_ids])))
        self.assertLess(
            max_nonarm,
            0.05,
            f"Non-arm joints slumped under gravity: max |qpos|={max_nonarm:.4f} rad",
        )

    @e2e_meta(test_id="T1-F1-05", tier=1, features=(1,), requires="m1")
    def test_t1_f1_05_mjcf_oracle_fk_reaching_both_arms(self) -> None:
        import mujoco
        import numpy as np

        model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML))
        rng = np.random.default_rng(1234)
        for arm, site_name in (("right", "r_hand_site"), ("left", "l_hand_site")):
            jnames = ARM_JOINTS[arm]
            jids = [model.joint(n).id for n in jnames]
            qpos_ids = np.array([model.jnt_qposadr[j] for j in jids])
            act_ids = np.array([model.actuator(f"act_{n}").id for n in jnames])
            site_id = model.site(site_name).id
            low = model.jnt_range[jids, 0]
            high = model.jnt_range[jids, 1]

            for sample_idx in range(5):
                data = mujoco.MjData(model)
                q_goal = rng.uniform(low + 0.1 * (high - low), high - 0.1 * (high - low))
                data.qpos[qpos_ids] = q_goal
                mujoco.mj_kinematics(model, data)
                target_pos = data.site_xpos[site_id].copy()

                mujoco.mj_resetData(model, data)
                data.ctrl[act_ids] = q_goal
                for _ in range(250):
                    mujoco.mj_step(model, data)
                err = float(np.linalg.norm(data.site_xpos[site_id] - target_pos))
                self.assertLess(
                    err,
                    0.035,
                    f"Oracle FK error too large for {arm} sample {sample_idx}: {err:.4f} m",
                )

    # =========================================================================
    # Feature 2: InMoovReachEnv Right & Left Arm Stepping, Reset, Isolation (F2)
    # =========================================================================

    @e2e_meta(test_id="T1-F2-01", tier=1, features=(2,), requires="m1")
    def test_t1_f2_01_env_gymnasium_check_env_both_arms(self) -> None:
        from gymnasium.utils.env_checker import check_env

        for arm in ("right", "left"):
            env = self.create_env(arm=arm)
            check_env(env, skip_render_check=True)

    @e2e_meta(test_id="T1-F2-02", tier=1, features=(2,), requires="m1")
    def test_t1_f2_02_env_reset_obs_info_and_mocap_sync(self) -> None:
        import numpy as np

        for arm in ("right", "left"):
            env = self.create_env(arm=arm)
            obs, info = env.reset(seed=123)
            self.assertEqual(obs.shape, (19,))
            self.assertEqual(obs.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(obs)))
            self.assertIn("distance", info)
            self.assertIsInstance(info["distance"], float)
            self.assertTrue(math.isfinite(info["distance"]))
            mocap_pos = env.data.mocap_pos[env.target_mocap_id]
            np.testing.assert_allclose(obs[13:16], mocap_pos, atol=1e-5)
            np.testing.assert_allclose(obs[16:19], obs[13:16] - obs[10:13], atol=1e-5)

    @e2e_meta(test_id="T1-F2-03", tier=1, features=(2,), requires="m1")
    def test_t1_f2_03_env_step_reward_and_truncation(self) -> None:
        import numpy as np

        for arm in ("right", "left"):
            env = self.create_env(arm=arm)
            env.reset(seed=7)
            action = np.array([0.2, -0.2, 0.1, -0.1, 0.05], dtype=np.float32)
            for step_idx in range(1, 121):
                obs, reward, terminated, truncated, info = env.step(action)
                self.assertEqual(obs.shape, (19,))
                self.assertTrue(np.all(np.isfinite(obs)))
                self.assertTrue(math.isfinite(reward))
                self.assertFalse(terminated)
                self.assertIsInstance(info["distance"], float)
                self.assertIsInstance(info["is_success"], bool)
                if step_idx < 120:
                    self.assertFalse(truncated)
                else:
                    self.assertTrue(truncated)

    @e2e_meta(test_id="T1-F2-04", tier=1, features=(2,), requires="m1")
    def test_t1_f2_04_env_inactive_arm_isolation(self) -> None:
        import numpy as np

        for active, inactive in (("right", "left"), ("left", "right")):
            env = self.create_env(arm=active)
            env_idle = self.create_env(arm=active)
            env.reset(seed=55)
            env_idle.reset(seed=55)
            inact_jids = [env.model.joint(n).id for n in ARM_JOINTS[inactive]]
            inact_qpos_ids = np.array([env.model.jnt_qposadr[j] for j in inact_jids])
            inact_act_ids = np.array(
                [env.model.actuator(f"act_{n}").id for n in ARM_JOINTS[inactive]]
            )
            ctrl0 = env.data.ctrl[inact_act_ids].copy()
            expected_neutral = np.clip(
                0.0,
                env.model.actuator_ctrlrange[inact_act_ids, 0],
                env.model.actuator_ctrlrange[inact_act_ids, 1],
            )
            np.testing.assert_allclose(ctrl0, expected_neutral, atol=1e-6)

            max_act = np.ones(5, dtype=np.float32)
            zero_act = np.zeros(5, dtype=np.float32)
            for _ in range(50):
                env.step(max_act)
                env_idle.step(zero_act)

            np.testing.assert_allclose(env.data.ctrl[inact_act_ids], ctrl0, atol=1e-7)
            settle_err = float(np.max(np.abs(env.data.qpos[inact_qpos_ids] - ctrl0)))
            self.assertLess(
                settle_err,
                0.05,
                f"Inactive {inactive} arm did not stay near clamped neutral ctrl0 (err={settle_err:.4f} rad)",
            )
            coupling_drift = float(
                np.max(np.abs(env.data.qpos[inact_qpos_ids] - env_idle.data.qpos[inact_qpos_ids]))
            )
            self.assertLess(
                coupling_drift,
                0.01,
                f"Active {active} arm motion coupled into inactive {inactive} arm (drift={coupling_drift:.4f} rad)",
            )

    @e2e_meta(test_id="T1-F2-05", tier=1, features=(2,), requires="m1")
    def test_t1_f2_05_env_success_threshold_info_consistency(self) -> None:
        import numpy as np

        zero = np.zeros(5, dtype=np.float32)
        env_loose = self.create_env(arm="right", success_threshold=10.0)
        env_strict = self.create_env(arm="right", success_threshold=0.0)
        env_loose.reset(seed=99)
        env_strict.reset(seed=99)

        _, r_loose, _, _, info_loose = env_loose.step(zero)
        _, r_strict, _, _, info_strict = env_strict.step(zero)

        self.assertTrue(info_loose["is_success"])
        self.assertFalse(info_strict["is_success"])
        self.assertAlmostEqual(r_loose - r_strict, 2.0, places=4)

    # =========================================================================
    # Feature 3: Headless Rendering & Camera Framing (F3)
    # =========================================================================

    @e2e_meta(test_id="T1-F3-01", tier=1, features=(3,), requires="m1")
    def test_t1_f3_01_render_rgb_array_shape_dtype_both_arms(self) -> None:
        import numpy as np

        for arm in ("right", "left"):
            env = self.create_env(arm=arm, render_mode="rgb_array")
            env.reset(seed=11)
            for _ in range(5):
                env.step(np.array([0.2, -0.2, 0.1, 0.0, 0.0], dtype=np.float32))
            frame = env.render()
            self.assertIsNotNone(frame)
            self.assertEqual(frame.shape, (480, 640, 3))
            self.assertEqual(frame.dtype, np.uint8)
            self.assertGreater(float(np.std(frame)), 5.0)

    @e2e_meta(test_id="T1-F3-02", tier=1, features=(3,), requires="m1")
    def test_t1_f3_02_render_egl_headless_backend_works(self) -> None:
        code = (
            "import sys, numpy as np; sys.path.insert(0, '.'); "
            "from envs import InMoovReachEnv; "
            "e = InMoovReachEnv(arm='right', render_mode='rgb_array'); "
            "e.reset(seed=1); f = e.render(); e.close(); "
            "assert f.shape == (480, 640, 3) and f.dtype == np.uint8 and f.std() > 5.0"
        )
        proc = run_python_code(code, env_overrides={"MUJOCO_GL": "egl"})
        self.assertEqual(
            proc.returncode,
            0,
            f"EGL headless render failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    @e2e_meta(test_id="T1-F3-03", tier=1, features=(3,), requires="m1")
    def test_t1_f3_03_render_frames_change_during_arm_motion(self) -> None:
        import numpy as np

        env = self.create_env(arm="right", render_mode="rgb_array")
        env.reset(seed=21)
        f0 = env.render().copy()
        act = np.array([1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float32)
        for _ in range(15):
            env.step(act)
        f1 = env.render().copy()
        diff = float(np.mean(np.abs(f1.astype(np.float32) - f0.astype(np.float32))))
        self.assertGreater(diff, 0.5, f"Frames did not reflect arm motion (diff={diff:.4f})")

    @e2e_meta(test_id="T1-F3-04", tier=1, features=(3,), requires="m1")
    def test_t1_f3_04_render_camera_front_right_exists_and_targets_torso(self) -> None:
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML))
        cam_id = model.camera("front_right").id
        torso_id = model.body("torso_link").id
        self.assertGreaterEqual(cam_id, 0)
        self.assertEqual(int(model.cam_targetbodyid[cam_id]), int(torso_id))

    @e2e_meta(test_id="T1-F3-05", tier=1, features=(3,), requires="m1")
    def test_t1_f3_05_render_metadata_contract_25fps(self) -> None:
        import numpy as np

        ensure_repo_on_syspath()
        from envs.inmoov_reach_env import InMoovReachEnv

        self.assertEqual(InMoovReachEnv.metadata["render_modes"], ["rgb_array"])
        self.assertEqual(InMoovReachEnv.metadata["render_fps"], 25)

        env = self.create_env(arm="left", render_mode="rgb_array")
        env.reset(seed=33)
        for _ in range(10):
            env.step(np.zeros(5, dtype=np.float32))
            frame = env.render()
            self.assertEqual(frame.shape, (480, 640, 3))
            self.assertEqual(frame.dtype, np.uint8)

    # =========================================================================
    # Feature 4: scripts/train_ppo.py CLI, Threading & Artifact Outputs (F4)
    # =========================================================================

    @e2e_meta(test_id="T1-F4-01", tier=1, features=(4,), requires="m1")
    def test_t1_f4_01_train_cli_right_single_env_smoke(self) -> None:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        tmp = self.make_temp_dir("t1_f4_01_")
        save_dir = tmp / "ckpt"
        log_dir = tmp / "logs"
        proc = run_script(
            "scripts/train_ppo.py",
            [
                "--arm",
                "right",
                "--n-envs",
                "1",
                "--total-timesteps",
                "256",
                "--seed",
                "42",
                "--save-dir",
                str(save_dir),
                "--log-dir",
                str(log_dir),
            ],
            timeout=180,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"train_ppo.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        final_zip = save_dir / "ppo_inmoov_right_final.zip"
        vec_pkl = save_dir / "ppo_inmoov_right_vecnormalize.pkl"
        self.assertTrue(final_zip.exists())
        self.assertTrue(vec_pkl.exists())
        self.assertTrue(list(log_dir.rglob("events.out.tfevents.*")))

        obs_shape, act_shape = check_model_weights_finite(final_zip)
        self.assertEqual(obs_shape, (19,))
        self.assertEqual(act_shape, (5,))
        _ = PPO.load(str(final_zip), device="cpu")
        env = self.create_env(arm="right")
        vn = VecNormalize.load(str(vec_pkl), DummyVecEnv([lambda: env]))
        self.assertEqual(vn.obs_rms.mean.shape, (19,))

    @e2e_meta(test_id="T1-F4-02", tier=1, features=(4,), requires="m1")
    def test_t1_f4_02_train_cli_left_subproc_vecenv_smoke(self) -> None:
        tmp = self.make_temp_dir("t1_f4_02_")
        save_dir = tmp / "ckpt"
        log_dir = tmp / "logs"
        proc = run_script(
            "scripts/train_ppo.py",
            [
                "--arm",
                "left",
                "--n-envs",
                "2",
                "--total-timesteps",
                "512",
                "--seed",
                "12",
                "--save-dir",
                str(save_dir),
                "--log-dir",
                str(log_dir),
            ],
            timeout=180,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"SubprocVecEnv train failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertTrue((save_dir / "ppo_inmoov_left_final.zip").exists())
        self.assertTrue((save_dir / "ppo_inmoov_left_vecnormalize.pkl").exists())
        self.assertIn("Saved final model", proc.stdout)

    @e2e_meta(test_id="T1-F4-03", tier=1, features=(4,), requires="m1")
    def test_t1_f4_03_train_cli_per_arm_eval_callback_logging(self) -> None:
        import numpy as np

        smoke = get_shared_smoke_training(arm="left", total_timesteps=10000)
        self.assertTrue(smoke["best_model"].exists(), "Missing best_model.zip after 10k steps")
        periodic = list(smoke["save_dir"].glob("ppo_inmoov_left_*_steps.zip"))
        self.assertTrue(periodic, "Missing periodic CheckpointCallback zip after 10k steps")
        self.assertTrue(
            smoke["eval_npz"].exists(),
            f"Missing per-arm EvalCallback log at {smoke['eval_npz']}",
        )
        data = np.load(str(smoke["eval_npz"]))
        self.assertTrue(np.all(np.isfinite(data["results"])))
        self.assertTrue(np.all(np.isfinite(data["ep_lengths"])))

    @e2e_meta(test_id="T1-F4-04", tier=1, features=(4,), requires="m1")
    def test_t1_f4_04_train_cli_seed_reproducibility_smoke(self) -> None:
        import numpy as np
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        means = []
        for idx in range(2):
            tmp = self.make_temp_dir(f"t1_f4_04_{idx}_")
            save_dir = tmp / "ckpt"
            log_dir = tmp / "logs"
            proc = run_script(
                "scripts/train_ppo.py",
                [
                    "--arm",
                    "right",
                    "--n-envs",
                    "1",
                    "--total-timesteps",
                    "256",
                    "--seed",
                    "77",
                    "--save-dir",
                    str(save_dir),
                    "--log-dir",
                    str(log_dir),
                ],
                timeout=180,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            env = self.create_env(arm="right")
            vn = VecNormalize.load(
                str(save_dir / "ppo_inmoov_right_vecnormalize.pkl"),
                DummyVecEnv([lambda: env]),
            )
            means.append(vn.obs_rms.mean.copy())
        np.testing.assert_allclose(means[0], means[1], atol=1e-6)

    @e2e_meta(test_id="T1-F4-05", tier=1, features=(4,), requires="m1")
    def test_t1_f4_05_train_cli_finite_tensorboard_scalars(self) -> None:
        smoke = get_shared_smoke_training(arm="right", total_timesteps=256)
        scalars = read_tb_scalars(smoke["log_dir"])
        self.assertTrue(scalars, f"No TensorBoard scalars found under {smoke['log_dir']}")
        for tag, pts in scalars.items():
            self.assertTrue(pts, f"Empty scalar series for {tag}")
            for step, val in pts:
                self.assertTrue(math.isfinite(val), f"Non-finite TB value {tag}@{step}={val}")

    # =========================================================================
    # Feature 5: scripts/eval_policy.py CLI, Defaults, Metrics & Video (F5)
    # =========================================================================

    @e2e_meta(test_id="T1-F5-01", tier=1, features=(5,), requires="m1")
    def test_t1_f5_01_eval_cli_right_smoke_metrics_output(self) -> None:
        smoke = get_shared_smoke_training(arm="right", total_timesteps=256)
        proc = run_script(
            "scripts/eval_policy.py",
            [
                "--arm",
                "right",
                "--model",
                str(smoke["final_model"]),
                "--vecnorm",
                str(smoke["vecnorm"]),
                "--episodes",
                "3",
            ],
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = parse_eval_stdout(proc.stdout)
        self.assertEqual(parsed.get("episodes"), 3)
        self.assertEqual(parsed.get("arm"), "right")
        self.assertIn("success_rate", parsed)
        self.assertIn("distance", parsed)
        self.assertIn("reward", parsed)
        self.assertIn("length", parsed)

    @e2e_meta(test_id="T1-F5-02", tier=1, features=(5,), requires="m1")
    def test_t1_f5_02_eval_cli_left_arm_aware_default_vecnorm(self) -> None:
        import shutil

        left_smoke = get_shared_smoke_training(arm="left", total_timesteps=256)
        right_smoke = get_shared_smoke_training(arm="right", total_timesteps=256)
        iso_dir = self.make_temp_dir("t1_f5_02_")
        iso_model = iso_dir / "left_only.zip"
        shutil.copy2(left_smoke["final_model"], iso_model)
        # Put right-arm vecnorm in same dir to ensure --arm left NEVER silently loads right vecnorm.
        shutil.copy2(right_smoke["vecnorm"], iso_dir / "ppo_inmoov_right_vecnormalize.pkl")

        proc_missing = run_script(
            "scripts/eval_policy.py",
            [
                "--arm",
                "left",
                "--model",
                str(iso_model),
                "--episodes",
                "1",
            ],
            timeout=120,
        )
        self.assertNotEqual(
            proc_missing.returncode,
            0,
            "eval_policy.py --arm left without --vecnorm succeeded when left vecnorm was absent",
        )

        # Now place matching left vecnorm next to model; omitted --vecnorm should auto-resolve left.
        shutil.copy2(left_smoke["vecnorm"], iso_dir / "ppo_inmoov_left_vecnormalize.pkl")
        proc_auto = run_script(
            "scripts/eval_policy.py",
            [
                "--arm",
                "left",
                "--model",
                str(iso_model),
                "--episodes",
                "1",
            ],
            timeout=120,
        )
        self.assertEqual(proc_auto.returncode, 0, proc_auto.stderr)

        # Explicit matching left vecnorm also succeeds.
        proc_explicit = run_script(
            "scripts/eval_policy.py",
            [
                "--arm",
                "left",
                "--model",
                str(left_smoke["final_model"]),
                "--vecnorm",
                str(left_smoke["vecnorm"]),
                "--episodes",
                "2",
            ],
            timeout=120,
        )
        self.assertEqual(proc_explicit.returncode, 0, proc_explicit.stderr)

    @e2e_meta(test_id="T1-F5-03", tier=1, features=(5,), requires="m1")
    def test_t1_f5_03_eval_cli_reward_and_length_stats_present(self) -> None:
        smoke = get_shared_smoke_training(arm="right", total_timesteps=256)
        proc = run_script(
            "scripts/eval_policy.py",
            [
                "--arm",
                "right",
                "--model",
                str(smoke["final_model"]),
                "--vecnorm",
                str(smoke["vecnorm"]),
                "--episodes",
                "4",
            ],
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = parse_eval_stdout(proc.stdout)
        self.assertIn("reward", parsed, f"Missing reward stats in:\n{proc.stdout}")
        self.assertIn("length", parsed, f"Missing length stats in:\n{proc.stdout}")
        self.assertIn("distance", parsed, f"Missing distance stats in:\n{proc.stdout}")
        self.assertAlmostEqual(parsed["length"]["mean"], 120.0, places=1)

    @e2e_meta(test_id="T1-F5-04", tier=1, features=(5,), requires="m1")
    def test_t1_f5_04_eval_cli_video_mp4_valid_ffprobe(self) -> None:
        smoke = get_shared_smoke_training(arm="right", total_timesteps=256)
        tmp = self.make_temp_dir("t1_f5_04_")
        mp4 = tmp / "smoke.mp4"
        proc = run_script(
            "scripts/eval_policy.py",
            [
                "--arm",
                "right",
                "--model",
                str(smoke["final_model"]),
                "--vecnorm",
                str(smoke["vecnorm"]),
                "--episodes",
                "2",
                "--video",
                str(mp4),
            ],
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(mp4.exists() and mp4.stat().st_size > 1000)
        meta = probe_video(mp4)
        self.assertEqual(meta["codec_name"], "h264")
        self.assertEqual((meta["width"], meta["height"]), (640, 480))
        self.assertEqual(meta["r_frame_rate"], "25/1")
        self.assertGreater(meta["duration"], 4.0)

    @e2e_meta(test_id="T1-F5-05", tier=1, features=(5,), requires="m1")
    def test_t1_f5_05_eval_cli_video_no_post_reset_jump_frame(self) -> None:
        import imageio.v2 as imageio
        import numpy as np

        smoke = get_shared_smoke_training(arm="right", total_timesteps=256)
        tmp = self.make_temp_dir("t1_f5_05_")
        mp4 = tmp / "ep0.mp4"
        proc = run_script(
            "scripts/eval_policy.py",
            [
                "--arm",
                "right",
                "--model",
                str(smoke["final_model"]),
                "--vecnorm",
                str(smoke["vecnorm"]),
                "--episodes",
                "2",
                "--video",
                str(mp4),
            ],
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        meta = probe_video(mp4)
        self.assertIn(meta["nb_read_frames"], (120, 121))

        reader = imageio.get_reader(str(mp4))
        try:
            frames = [np.asarray(fr, dtype=np.float32) for fr in reader]
        finally:
            reader.close()

        step_diffs = [float(np.mean(np.abs(frames[i + 1] - frames[i]))) for i in range(len(frames) - 2)]
        last_diff = float(np.mean(np.abs(frames[-1] - frames[-2])))
        p95_diff = float(np.percentile(step_diffs, 95))
        # A post-auto-reset final frame jumps to episode 1's reset pose & target marker.
        self.assertLessEqual(
            last_diff,
            max(p95_diff * 1.8, 0.8),
            f"Final frame looks like a post-reset jump (last_diff={last_diff:.3f}, p95={p95_diff:.3f})",
        )

    # =========================================================================
    # Feature 6: Full PPO Training & 10-Ep Eval + Video — Right Arm (M2) (F6)
    # =========================================================================

    @e2e_meta(test_id="T1-F6-01", tier=1, features=(6,), requires="m2")
    def test_t1_f6_01_m2_right_best_and_final_models_loadable(self) -> None:
        best_zip = ROOT / "checkpoints" / "ppo_inmoov_right_best" / "best_model.zip"
        final_zip = ROOT / "checkpoints" / "ppo_inmoov_right_final.zip"
        for p in (best_zip, final_zip):
            self.assertTrue(p.exists(), f"Missing M2 model: {p}")
            self.assertGreater(p.stat().st_size, 100_000, f"Model file suspiciously small: {p}")
            obs_shape, act_shape = check_model_weights_finite(p)
            self.assertEqual(obs_shape, (19,))
            self.assertEqual(act_shape, (5,))

    @e2e_meta(test_id="T1-F6-02", tier=1, features=(6,), requires="m2")
    def test_t1_f6_02_m2_right_vecnormalize_stats_and_periodic_ckpts(self) -> None:
        import numpy as np
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        vec_pkl = ROOT / "checkpoints" / "ppo_inmoov_right_vecnormalize.pkl"
        self.assertTrue(vec_pkl.exists(), f"Missing {vec_pkl}")
        env = self.create_env(arm="right")
        vn = VecNormalize.load(str(vec_pkl), DummyVecEnv([lambda: env]))
        self.assertEqual(vn.obs_rms.mean.shape, (19,))
        self.assertTrue(np.all(np.isfinite(vn.obs_rms.mean)))
        self.assertTrue(np.all(vn.obs_rms.var > 0.0))
        self.assertGreaterEqual(float(vn.obs_rms.count), 300_000.0)

        periodic = list((ROOT / "checkpoints").glob("ppo_inmoov_right_*_steps.zip"))
        self.assertGreaterEqual(len(periodic), 10)
        max_steps = max(int(p.stem.split("_")[-2]) for p in periodic)
        self.assertGreaterEqual(max_steps, 290_000)

    @e2e_meta(test_id="T1-F6-03", tier=1, features=(6,), requires="m2")
    def test_t1_f6_03_m2_right_evaluations_npz_and_tensorboard_valid(self) -> None:
        import numpy as np

        eval_npz = ROOT / "logs" / "ppo_inmoov_right" / "evaluations.npz"
        self.assertTrue(eval_npz.exists(), f"Missing {eval_npz}")
        data = np.load(str(eval_npz))
        self.assertGreaterEqual(int(data["timesteps"][-1]), 290_000)
        self.assertGreaterEqual(len(data["timesteps"]), 20)
        self.assertTrue(np.all(np.isfinite(data["results"])))
        self.assertTrue(np.all(np.isfinite(data["ep_lengths"])))
        mean_rewards = np.mean(data["results"], axis=1)
        self.assertGreater(float(np.max(mean_rewards)), float(mean_rewards[0]))

        tb_dirs = sorted(
            [p for p in (ROOT / "logs").glob("ppo_inmoov_right_*") if p.is_dir()],
            key=lambda p: p.stat().st_mtime,
        )
        self.assertTrue(tb_dirs, "Missing right-arm TensorBoard log directory")
        max_tb_step = 0
        any_scalars = False
        for tb_dir in tb_dirs:
            scalars = read_tb_scalars(tb_dir)
            if scalars:
                any_scalars = True
            for tag, pts in scalars.items():
                for step, val in pts:
                    self.assertTrue(math.isfinite(val), f"Non-finite TB {tag}@{step}={val}")
                    max_tb_step = max(max_tb_step, step)
        self.assertTrue(any_scalars, "Empty right-arm TensorBoard scalars")
        self.assertGreaterEqual(max_tb_step, 290_000)

    @e2e_meta(test_id="T1-F6-04", tier=1, features=(6,), requires="m2")
    def test_t1_f6_04_m2_right_eval_best_model_10_episodes_and_beats_random(self) -> None:
        import numpy as np

        best_zip = ROOT / "checkpoints" / "ppo_inmoov_right_best" / "best_model.zip"
        self.assertTrue(best_zip.exists(), f"Missing {best_zip}")
        proc = run_script(
            "scripts/eval_policy.py",
            ["--arm", "right", "--model", str(best_zip), "--episodes", "10"],
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = parse_eval_stdout(proc.stdout)
        self.assertEqual(parsed.get("episodes"), 10)
        self.assertIn("distance", parsed)
        trained_dist = parsed["distance"]["mean"]

        # Random baseline across 10 episodes
        env = self.create_env(arm="right")
        rng = np.random.default_rng(100)
        rand_dists = []
        for ep in range(10):
            env.reset(seed=100 + ep)
            for _ in range(120):
                _, _, _, _, info = env.step(rng.uniform(-1.0, 1.0, size=5).astype(np.float32))
            rand_dists.append(info["distance"])
        rand_mean = float(np.mean(rand_dists))
        self.assertLess(trained_dist, 0.15)
        self.assertLess(trained_dist, rand_mean * 0.7)

    @e2e_meta(test_id="T1-F6-05", tier=1, features=(6,), requires="m2")
    def test_t1_f6_05_m2_right_eval_video_exists_ffprobe_and_decodable(self) -> None:
        import imageio.v2 as imageio
        import numpy as np

        mp4 = ROOT / "logs" / "eval_right.mp4"
        self.assertTrue(mp4.exists(), f"Missing {mp4}")
        self.assertGreater(mp4.stat().st_size, 10_000)
        meta = probe_video(mp4)
        self.assertEqual(meta["codec_name"], "h264")
        self.assertEqual((meta["width"], meta["height"]), (640, 480))
        self.assertEqual(meta["r_frame_rate"], "25/1")
        self.assertGreaterEqual(meta["duration"], 4.0)
        self.assertGreaterEqual(meta["nb_read_frames"], 100)

        reader = imageio.get_reader(str(mp4))
        try:
            frames = [np.asarray(fr) for fr in reader]
        finally:
            reader.close()
        self.assertGreaterEqual(len(frames), 100)
        for idx in (0, len(frames) // 2, -1):
            self.assertEqual(frames[idx].shape, (480, 640, 3))
            self.assertEqual(frames[idx].dtype, np.uint8)
        motion = float(
            np.mean(np.abs(frames[len(frames) // 2].astype(np.float32) - frames[0].astype(np.float32)))
        )
        self.assertGreater(motion, 0.5)

    # =========================================================================
    # Feature 7: Full PPO Training & 10-Ep Eval + Video — Left Arm (M3) (F7)
    # =========================================================================

    @e2e_meta(test_id="T1-F7-01", tier=1, features=(7,), requires="m3")
    def test_t1_f7_01_m3_left_best_and_final_models_loadable(self) -> None:
        best_zip = ROOT / "checkpoints" / "ppo_inmoov_left_best" / "best_model.zip"
        final_zip = ROOT / "checkpoints" / "ppo_inmoov_left_final.zip"
        for p in (best_zip, final_zip):
            self.assertTrue(p.exists(), f"Missing M3 model: {p}")
            self.assertGreater(p.stat().st_size, 100_000)
            obs_shape, act_shape = check_model_weights_finite(p)
            self.assertEqual(obs_shape, (19,))
            self.assertEqual(act_shape, (5,))

    @e2e_meta(test_id="T1-F7-02", tier=1, features=(7,), requires="m3")
    def test_t1_f7_02_m3_left_vecnormalize_stats_and_periodic_ckpts(self) -> None:
        import numpy as np
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        vec_pkl = ROOT / "checkpoints" / "ppo_inmoov_left_vecnormalize.pkl"
        self.assertTrue(vec_pkl.exists(), f"Missing {vec_pkl}")
        env = self.create_env(arm="left")
        vn = VecNormalize.load(str(vec_pkl), DummyVecEnv([lambda: env]))
        self.assertEqual(vn.obs_rms.mean.shape, (19,))
        self.assertTrue(np.all(np.isfinite(vn.obs_rms.mean)))
        self.assertTrue(np.all(vn.obs_rms.var > 0.0))
        self.assertGreaterEqual(float(vn.obs_rms.count), 300_000.0)

        periodic = list((ROOT / "checkpoints").glob("ppo_inmoov_left_*_steps.zip"))
        self.assertGreaterEqual(len(periodic), 10)
        max_steps = max(int(p.stem.split("_")[-2]) for p in periodic)
        self.assertGreaterEqual(max_steps, 290_000)

    @e2e_meta(test_id="T1-F7-03", tier=1, features=(7,), requires="m3")
    def test_t1_f7_03_m3_left_evaluations_npz_and_tensorboard_valid(self) -> None:
        import numpy as np

        eval_npz = ROOT / "logs" / "ppo_inmoov_left" / "evaluations.npz"
        self.assertTrue(eval_npz.exists(), f"Missing {eval_npz}")
        data = np.load(str(eval_npz))
        self.assertGreaterEqual(int(data["timesteps"][-1]), 290_000)
        self.assertGreaterEqual(len(data["timesteps"]), 20)
        self.assertTrue(np.all(np.isfinite(data["results"])))
        self.assertTrue(np.all(np.isfinite(data["ep_lengths"])))
        mean_rewards = np.mean(data["results"], axis=1)
        self.assertGreater(float(np.max(mean_rewards)), float(mean_rewards[0]))

        tb_dirs = sorted(
            [p for p in (ROOT / "logs").glob("ppo_inmoov_left_*") if p.is_dir()],
            key=lambda p: p.stat().st_mtime,
        )
        self.assertTrue(tb_dirs, "Missing left-arm TensorBoard log directory")
        max_tb_step = 0
        any_scalars = False
        for tb_dir in tb_dirs:
            scalars = read_tb_scalars(tb_dir)
            if scalars:
                any_scalars = True
            for tag, pts in scalars.items():
                for step, val in pts:
                    self.assertTrue(math.isfinite(val), f"Non-finite TB {tag}@{step}={val}")
                    max_tb_step = max(max_tb_step, step)
        self.assertTrue(any_scalars, "Empty left-arm TensorBoard scalars")
        self.assertGreaterEqual(max_tb_step, 290_000)

    @e2e_meta(test_id="T1-F7-04", tier=1, features=(7,), requires="m3")
    def test_t1_f7_04_m3_left_eval_best_model_10_episodes_and_beats_random(self) -> None:
        import numpy as np

        best_zip = ROOT / "checkpoints" / "ppo_inmoov_left_best" / "best_model.zip"
        self.assertTrue(best_zip.exists(), f"Missing {best_zip}")
        proc = run_script(
            "scripts/eval_policy.py",
            ["--arm", "left", "--model", str(best_zip), "--episodes", "10"],
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = parse_eval_stdout(proc.stdout)
        self.assertEqual(parsed.get("episodes"), 10)
        trained_dist = parsed["distance"]["mean"]

        env = self.create_env(arm="left")
        rng = np.random.default_rng(200)
        rand_dists = []
        for ep in range(10):
            env.reset(seed=200 + ep)
            for _ in range(120):
                _, _, _, _, info = env.step(rng.uniform(-1.0, 1.0, size=5).astype(np.float32))
            rand_dists.append(info["distance"])
        rand_mean = float(np.mean(rand_dists))
        self.assertLess(trained_dist, 0.15)
        self.assertLess(trained_dist, rand_mean * 0.7)

    @e2e_meta(test_id="T1-F7-05", tier=1, features=(7,), requires="m3")
    def test_t1_f7_05_m3_left_eval_video_exists_ffprobe_and_decodable(self) -> None:
        import imageio.v2 as imageio
        import numpy as np

        mp4 = ROOT / "logs" / "eval_left.mp4"
        self.assertTrue(mp4.exists(), f"Missing {mp4}")
        self.assertGreater(mp4.stat().st_size, 10_000)
        meta = probe_video(mp4)
        self.assertEqual(meta["codec_name"], "h264")
        self.assertEqual((meta["width"], meta["height"]), (640, 480))
        self.assertEqual(meta["r_frame_rate"], "25/1")
        self.assertGreaterEqual(meta["duration"], 4.0)
        self.assertGreaterEqual(meta["nb_read_frames"], 100)

        reader = imageio.get_reader(str(mp4))
        try:
            frames = [np.asarray(fr) for fr in reader]
        finally:
            reader.close()
        self.assertGreaterEqual(len(frames), 100)
        for idx in (0, len(frames) // 2, -1):
            self.assertEqual(frames[idx].shape, (480, 640, 3))
            self.assertEqual(frames[idx].dtype, np.uint8)
        motion = float(
            np.mean(np.abs(frames[len(frames) // 2].astype(np.float32) - frames[0].astype(np.float32)))
        )
        self.assertGreater(motion, 0.5)

    # =========================================================================
    # Feature 8: Cross-Arm Consistency, Isolation & Diagnostics (F8)
    # =========================================================================

    @e2e_meta(test_id="T1-F8-01", tier=1, features=(8,), requires="m1")
    def test_t1_f8_01_cross_arm_mjcf_joint_and_actuator_symmetry(self) -> None:
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        self.assertEqual(len(ARM_JOINTS["right"]), len(ARM_JOINTS["left"]))
        for rj, lj in zip(ARM_JOINTS["right"], ARM_JOINTS["left"]):
            ra = model.actuator(f"act_{rj}").id
            la = model.actuator(f"act_{lj}").id
            self.assertEqual(model.actuator_gainprm[ra, 0], model.actuator_gainprm[la, 0])
            self.assertEqual(model.actuator_biasprm[ra, 1], model.actuator_biasprm[la, 1])

        r_site = data.site_xpos[model.site("r_hand_site").id]
        l_site = data.site_xpos[model.site("l_hand_site").id]
        self.assertAlmostEqual(float(r_site[0]), float(l_site[0]), places=2)
        self.assertAlmostEqual(float(r_site[1]), -float(l_site[1]), places=2)
        self.assertAlmostEqual(float(r_site[2]), float(l_site[2]), places=2)

    @e2e_meta(test_id="T1-F8-02", tier=1, features=(8,), requires="m1")
    def test_t1_f8_02_cross_arm_env_api_and_reward_parity(self) -> None:
        import numpy as np

        env_r = self.create_env(arm="right")
        env_l = self.create_env(arm="left")
        obs_r, info_r = env_r.reset(seed=99)
        obs_l, info_l = env_l.reset(seed=99)

        self.assertEqual(obs_r.shape, obs_l.shape)
        self.assertEqual(env_r.action_space, env_l.action_space)
        self.assertEqual(set(info_r.keys()), set(info_l.keys()))

        act = np.zeros(5, dtype=np.float32)
        _, rr, tmr, trr, ir = env_r.step(act)
        _, rl, tml, trl, il = env_l.step(act)
        self.assertTrue(math.isfinite(rr) and math.isfinite(rl))
        self.assertEqual((tmr, trr), (tml, trl))
        self.assertEqual(set(ir.keys()), set(il.keys()))

    @e2e_meta(test_id="T1-F8-03", tier=1, features=(8,), requires="m1")
    def test_t1_f8_03_cross_arm_cli_help_consistency_all_scripts(self) -> None:
        checks = [
            ("scripts/build_mjcf.py", ["--ws-src", "--out"]),
            (
                "scripts/train_ppo.py",
                ["--arm", "--n-envs", "--total-timesteps", "--seed", "--save-dir", "--log-dir"],
            ),
            ("scripts/eval_policy.py", ["--model", "--vecnorm", "--arm", "--episodes", "--video"]),
        ]
        for script_rel, flags in checks:
            proc = run_script(script_rel, ["--help"], timeout=30)
            self.assertEqual(proc.returncode, 0, f"{script_rel} --help failed: {proc.stderr}")
            for flag in flags:
                self.assertIn(flag, proc.stdout, f"{flag} missing from {script_rel} --help")

    @e2e_meta(test_id="T1-F8-04", tier=1, features=(8,), requires="m1")
    def test_t1_f8_04_cross_arm_shared_dir_isolation(self) -> None:
        tmp = self.make_temp_dir("t1_f8_04_")
        save_dir = tmp / "ckpt"
        log_dir = tmp / "logs"
        for arm in ("right", "left"):
            proc = run_script(
                "scripts/train_ppo.py",
                [
                    "--arm",
                    arm,
                    "--n-envs",
                    "1",
                    "--total-timesteps",
                    "128",
                    "--save-dir",
                    str(save_dir),
                    "--log-dir",
                    str(log_dir),
                ],
                timeout=180,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

        for arm in ("right", "left"):
            self.assertTrue((save_dir / f"ppo_inmoov_{arm}_final.zip").exists())
            self.assertTrue((save_dir / f"ppo_inmoov_{arm}_vecnormalize.pkl").exists())

    @e2e_meta(test_id="T1-F8-05", tier=1, features=(8,), requires="m3")
    def test_t1_f8_05_cross_arm_production_artifacts_distinct_and_parity(self) -> None:
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        import numpy as np

        from tests.e2e.helpers import sha256_file

        r_best = ROOT / "checkpoints" / "ppo_inmoov_right_best" / "best_model.zip"
        l_best = ROOT / "checkpoints" / "ppo_inmoov_left_best" / "best_model.zip"
        r_vec = ROOT / "checkpoints" / "ppo_inmoov_right_vecnormalize.pkl"
        l_vec = ROOT / "checkpoints" / "ppo_inmoov_left_vecnormalize.pkl"
        for p in (r_best, l_best, r_vec, l_vec):
            self.assertTrue(p.exists(), f"Missing production artifact: {p}")

        self.assertNotEqual(sha256_file(r_best), sha256_file(l_best))
        self.assertNotEqual(sha256_file(r_vec), sha256_file(l_vec))

        env_r = self.create_env(arm="right")
        env_l = self.create_env(arm="left")
        vn_r = VecNormalize.load(str(r_vec), DummyVecEnv([lambda: env_r]))
        vn_l = VecNormalize.load(str(l_vec), DummyVecEnv([lambda: env_l]))
        self.assertFalse(np.allclose(vn_r.obs_rms.mean, vn_l.obs_rms.mean))

        mr = probe_video(ROOT / "logs" / "eval_right.mp4")
        ml = probe_video(ROOT / "logs" / "eval_left.mp4")
        self.assertEqual((mr["width"], mr["height"], mr["codec_name"]), (ml["width"], ml["height"], ml["codec_name"]))
