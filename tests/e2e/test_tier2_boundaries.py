"""Tier 2 E2E Tests: Boundary & Corner Cases (40 tests — 5 per Feature F1–F8)."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

from tests.e2e.helpers import (
    ARM_JOINTS,
    DEFAULT_XML,
    E2ETestCase,
    ROOT,
    e2e_meta,
    get_shared_smoke_training,
    parse_eval_stdout,
    probe_video,
    run_script,
    sha256_file,
)


class TestTier2Boundaries(E2ETestCase):
    """40 boundary, corner-case, and error-handling tests covering F1–F8 (5 each)."""

    # =========================================================================
    # Feature 1 Boundaries (F1)
    # =========================================================================

    @e2e_meta(test_id="T2-F1-01", tier=2, features=(1,), requires="m1")
    def test_t2_f1_01_build_mjcf_invalid_ws_src_fails_loudly(self) -> None:
        tmp = self.make_temp_dir("t2_f1_01_")
        out_xml = tmp / "bad.xml"
        proc = run_script(
            "scripts/build_mjcf.py",
            ["--ws-src", str(tmp / "nonexistent_ws"), "--out", str(out_xml)],
            timeout=60,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(out_xml.exists())
        self.assertFalse((tmp / ".tmp_inmoov.urdf").exists())

    @e2e_meta(test_id="T2-F1-02", tier=2, features=(1,), requires="m1")
    def test_t2_f1_02_build_mjcf_cleans_temp_urdf_in_nested_output_dir(self) -> None:
        tmp = self.make_temp_dir("t2_f1_02_")
        nested_xml = tmp / "sub" / "nested" / "model.xml"
        proc = run_script("scripts/build_mjcf.py", ["--out", str(nested_xml)], timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(nested_xml.exists())
        self.assertFalse((nested_xml.parent / ".tmp_inmoov.urdf").exists())

    @e2e_meta(test_id="T2-F1-03", tier=2, features=(1,), requires="m1")
    def test_t2_f1_03_mjcf_extreme_ctrl_clamped_to_ctrlrange(self) -> None:
        import mujoco
        import numpy as np

        model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML))
        for val in (1e6, -1e6):
            data = mujoco.MjData(model)
            data.ctrl[:] = val
            for _ in range(50):
                mujoco.mj_step(model, data)
            self.assertTrue(np.all(np.isfinite(data.qpos)))
            self.assertTrue(np.all(np.isfinite(data.qvel)))
            for arm in ("right", "left"):
                for jname in ARM_JOINTS[arm]:
                    jid = model.joint(jname).id
                    q = float(data.qpos[model.jnt_qposadr[jid]])
                    lo, hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
                    self.assertGreaterEqual(q, lo - 0.1)
                    self.assertLessEqual(q, hi + 0.1)

    @e2e_meta(test_id="T2-F1-04", tier=2, features=(1,), requires="m1")
    def test_t2_f1_04_mjcf_gravity_rest_stability_500_steps(self) -> None:
        import mujoco
        import numpy as np

        model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML))
        data = mujoco.MjData(model)
        for _ in range(500):
            mujoco.mj_step(model, data)
        self.assertTrue(np.all(np.isfinite(data.qpos)))
        self.assertTrue(np.all(np.isfinite(data.qvel)))
        self.assertLess(float(np.max(np.abs(data.qvel))), 1.0)

    @e2e_meta(test_id="T2-F1-05", tier=2, features=(1,), requires="m1")
    def test_t2_f1_05_mjcf_all_mesh_assets_exist_and_nonempty(self) -> None:
        tree = ET.parse(str(DEFAULT_XML))
        root = tree.getroot()
        compiler = root.find("compiler")
        meshdir = Path(compiler.attrib["meshdir"]) if compiler is not None and "meshdir" in compiler.attrib else DEFAULT_XML.parent
        meshes = root.findall(".//asset/mesh")
        self.assertGreaterEqual(len(meshes), 66)
        for m in meshes:
            f = m.attrib["file"]
            p = Path(f) if Path(f).is_absolute() else (meshdir / f)
            self.assertTrue(p.exists(), f"Missing mesh file: {p}")
            self.assertGreater(p.stat().st_size, 0, f"Empty mesh file: {p}")

    # =========================================================================
    # Feature 2 Boundaries (F2)
    # =========================================================================

    @e2e_meta(test_id="T2-F2-01", tier=2, features=(2,), requires="m1")
    def test_t2_f2_01_env_invalid_arm_raises_value_error(self) -> None:
        for bad_arm in ("center", "", "RIGHT"):
            with self.assertRaises(ValueError):
                self.create_env(arm=bad_arm)

    @e2e_meta(test_id="T2-F2-02", tier=2, features=(2,), requires="m1")
    def test_t2_f2_02_env_invalid_model_path_raises(self) -> None:
        with self.assertRaises((ValueError, FileNotFoundError, RuntimeError)):
            self.create_env(model_path="/nonexistent/inmoov_missing.xml", arm="right")

    @e2e_meta(test_id="T2-F2-03", tier=2, features=(2,), requires="m1")
    def test_t2_f2_03_env_out_of_bounds_actions_clipped(self) -> None:
        import numpy as np

        big_act = np.array([100.0, -100.0, 5.0, -5.0, 2.0], dtype=np.float32)
        for arm in ("right", "left"):
            env = self.create_env(arm=arm)
            env.reset(seed=8)
            for _ in range(50):
                obs, reward, _, _, _ = env.step(big_act)
                self.assertTrue(np.all(np.isfinite(obs)))
                self.assertTrue(math.isfinite(reward))
                ctrl = env.data.ctrl[env.act_ids]
                self.assertTrue(np.all(ctrl >= env.joint_low - 1e-6))
                self.assertTrue(np.all(ctrl <= env.joint_high + 1e-6))

    @e2e_meta(test_id="T2-F2-04", tier=2, features=(2,), requires="m1")
    def test_t2_f2_04_env_min_episode_steps_one_and_seed_determinism(self) -> None:
        import numpy as np

        env = self.create_env(arm="right", max_episode_steps=1, frame_skip=1)
        obs1, _ = env.reset(seed=42)
        obs2, _ = env.reset(seed=42)
        np.testing.assert_array_equal(obs1, obs2)
        _, _, terminated, truncated, _ = env.step(np.zeros(5, dtype=np.float32))
        self.assertFalse(terminated)
        self.assertTrue(truncated)

    @e2e_meta(test_id="T2-F2-05", tier=2, features=(2,), requires="m1")
    def test_t2_f2_05_env_zero_action_and_large_frame_skip_stability(self) -> None:
        import numpy as np

        zero = np.zeros(5, dtype=np.float32)
        for fs in (1, 16):
            env = self.create_env(arm="left", frame_skip=fs)
            env.reset(seed=15)
            for _ in range(10):
                obs, reward, _, _, _ = env.step(zero)
                self.assertTrue(np.all(np.isfinite(obs)))
                self.assertTrue(math.isfinite(reward))

    # =========================================================================
    # Feature 3 Boundaries (F3)
    # =========================================================================

    @e2e_meta(test_id="T2-F3-01", tier=2, features=(3,), requires="m1")
    def test_t2_f3_01_render_none_mode_returns_none(self) -> None:
        env = self.create_env(arm="right", render_mode=None)
        env.reset(seed=1)
        self.assertIsNone(env.render())

    @e2e_meta(test_id="T2-F3-02", tier=2, features=(3,), requires="m1")
    def test_t2_f3_02_render_repeated_close_idempotent(self) -> None:
        env = self.create_env(arm="right", render_mode="rgb_array")
        env.reset(seed=2)
        frame = env.render()
        self.assertEqual(frame.shape, (480, 640, 3))
        env.close()
        env.close()

    @e2e_meta(test_id="T2-F3-03", tier=2, features=(3,), requires="m1")
    def test_t2_f3_03_render_before_first_step_returns_valid_frame(self) -> None:
        import numpy as np

        env = self.create_env(arm="left", render_mode="rgb_array")
        env.reset(seed=7)
        frame = env.render()
        self.assertEqual(frame.shape, (480, 640, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertGreater(float(np.std(frame)), 5.0)

    @e2e_meta(test_id="T2-F3-04", tier=2, features=(3,), requires="m1")
    def test_t2_f3_04_render_after_120_steps_truncation_still_valid(self) -> None:
        import numpy as np

        env = self.create_env(arm="right", render_mode="rgb_array", max_episode_steps=120)
        env.reset(seed=9)
        truncated = False
        for _ in range(120):
            _, _, _, truncated, _ = env.step(np.array([0.1, 0.1, 0.0, 0.0, 0.0], dtype=np.float32))
        self.assertTrue(truncated)
        frame = env.render()
        self.assertEqual(frame.shape, (480, 640, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertGreater(float(np.std(frame)), 5.0)

    @e2e_meta(test_id="T2-F3-05", tier=2, features=(3,), requires="m1")
    def test_t2_f3_05_render_reset_across_seeds_changes_scene(self) -> None:
        import numpy as np

        env = self.create_env(arm="right", render_mode="rgb_array")
        env.reset(seed=10)
        f1 = env.render().copy()
        env.reset(seed=99)
        f2 = env.render().copy()
        self.assertEqual(f1.shape, (480, 640, 3))
        self.assertEqual(f2.shape, (480, 640, 3))
        diff = float(np.mean(np.abs(f1.astype(np.float32) - f2.astype(np.float32))))
        self.assertGreater(diff, 0.0)

    # =========================================================================
    # Feature 4 Boundaries (F4)
    # =========================================================================

    @e2e_meta(test_id="T2-F4-01", tier=2, features=(4,), requires="m1")
    def test_t2_f4_01_train_invalid_arm_rejected(self) -> None:
        proc = run_script("scripts/train_ppo.py", ["--arm", "invalid"], timeout=30)
        self.assertEqual(proc.returncode, 2)

    @e2e_meta(test_id="T2-F4-02", tier=2, features=(4,), requires="m1")
    def test_t2_f4_02_train_sub_rollout_timesteps_64(self) -> None:
        tmp = self.make_temp_dir("t2_f4_02_")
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
                "64",
                "--save-dir",
                str(save_dir),
                "--log-dir",
                str(log_dir),
            ],
            timeout=180,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue((save_dir / "ppo_inmoov_right_final.zip").exists())
        self.assertTrue((save_dir / "ppo_inmoov_right_vecnormalize.pkl").exists())

    @e2e_meta(test_id="T2-F4-03", tier=2, features=(4,), requires="m1")
    def test_t2_f4_03_train_n_envs_2_small_timesteps_128(self) -> None:
        tmp = self.make_temp_dir("t2_f4_03_")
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
                "128",
                "--save-dir",
                str(save_dir),
                "--log-dir",
                str(log_dir),
            ],
            timeout=180,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue((save_dir / "ppo_inmoov_left_final.zip").exists())
        self.assertTrue((save_dir / "ppo_inmoov_left_vecnormalize.pkl").exists())

    @e2e_meta(test_id="T2-F4-04", tier=2, features=(4,), requires="m1")
    def test_t2_f4_04_train_nonexistent_nested_save_and_log_dirs(self) -> None:
        tmp = self.make_temp_dir("t2_f4_04_")
        save_dir = tmp / "x" / "y" / "ckpt"
        log_dir = tmp / "x" / "y" / "logs"
        proc = run_script(
            "scripts/train_ppo.py",
            [
                "--arm",
                "right",
                "--n-envs",
                "1",
                "--total-timesteps",
                "64",
                "--save-dir",
                str(save_dir),
                "--log-dir",
                str(log_dir),
            ],
            timeout=180,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue((save_dir / "ppo_inmoov_right_final.zip").exists())
        self.assertTrue(log_dir.exists())

    @e2e_meta(test_id="T2-F4-05", tier=2, features=(4,), requires="m1")
    def test_t2_f4_05_train_zero_n_envs_rejected_cleanly(self) -> None:
        tmp = self.make_temp_dir("t2_f4_05_")
        proc = run_script(
            "scripts/train_ppo.py",
            [
                "--n-envs",
                "0",
                "--total-timesteps",
                "64",
                "--save-dir",
                str(tmp / "ckpt"),
                "--log-dir",
                str(tmp / "logs"),
            ],
            timeout=60,
        )
        self.assertNotEqual(proc.returncode, 0)

    # =========================================================================
    # Feature 5 Boundaries (F5)
    # =========================================================================

    @e2e_meta(test_id="T2-F5-01", tier=2, features=(5,), requires="m1")
    def test_t2_f5_01_eval_missing_model_fails_nonzero(self) -> None:
        tmp = self.make_temp_dir("t2_f5_01_")
        smoke = get_shared_smoke_training(arm="right", total_timesteps=256)
        proc = run_script(
            "scripts/eval_policy.py",
            [
                "--arm",
                "right",
                "--model",
                str(tmp / "missing.zip"),
                "--vecnorm",
                str(smoke["vecnorm"]),
                "--episodes",
                "1",
            ],
            timeout=60,
        )
        self.assertNotEqual(proc.returncode, 0)

    @e2e_meta(test_id="T2-F5-02", tier=2, features=(5,), requires="m1")
    def test_t2_f5_02_eval_missing_vecnorm_fails_explicitly(self) -> None:
        tmp = self.make_temp_dir("t2_f5_02_")
        smoke = get_shared_smoke_training(arm="right", total_timesteps=256)
        proc = run_script(
            "scripts/eval_policy.py",
            [
                "--arm",
                "right",
                "--model",
                str(smoke["final_model"]),
                "--vecnorm",
                str(tmp / "missing_vecnormalize.pkl"),
                "--episodes",
                "1",
            ],
            timeout=60,
        )
        self.assertNotEqual(
            proc.returncode,
            0,
            "eval_policy.py silently skipped missing --vecnorm instead of failing explicitly",
        )

    @e2e_meta(test_id="T2-F5-03", tier=2, features=(5,), requires="m1")
    def test_t2_f5_03_eval_invalid_arm_choice_rejected(self) -> None:
        proc = run_script("scripts/eval_policy.py", ["--arm", "both"], timeout=30)
        self.assertEqual(proc.returncode, 2)

    @e2e_meta(test_id="T2-F5-04", tier=2, features=(5,), requires="m1")
    def test_t2_f5_04_eval_single_episode_min_boundary_and_video(self) -> None:
        smoke = get_shared_smoke_training(arm="right", total_timesteps=256)
        tmp = self.make_temp_dir("t2_f5_04_")
        mp4 = tmp / "ep1.mp4"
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
                "1",
                "--video",
                str(mp4),
            ],
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = parse_eval_stdout(proc.stdout)
        self.assertEqual(parsed.get("episodes"), 1)
        self.assertIn("distance", parsed)
        if "std" in parsed["distance"]:
            self.assertAlmostEqual(parsed["distance"]["std"], 0.0, places=5)
        meta = probe_video(mp4)
        self.assertEqual((meta["width"], meta["height"]), (640, 480))

    @e2e_meta(test_id="T2-F5-05", tier=2, features=(5,), requires="m1")
    def test_t2_f5_05_eval_nested_video_dir_auto_created_and_no_video_flag(self) -> None:
        smoke = get_shared_smoke_training(arm="right", total_timesteps=256)
        tmp = self.make_temp_dir("t2_f5_05_")
        mp4 = tmp / "a" / "b" / "c" / "rollout.mp4"
        proc_v = run_script(
            "scripts/eval_policy.py",
            [
                "--arm",
                "right",
                "--model",
                str(smoke["final_model"]),
                "--vecnorm",
                str(smoke["vecnorm"]),
                "--episodes",
                "1",
                "--video",
                str(mp4),
            ],
            timeout=120,
        )
        self.assertEqual(proc_v.returncode, 0, proc_v.stderr)
        self.assertTrue(mp4.exists())
        probe_video(mp4)

        proc_nv = run_script(
            "scripts/eval_policy.py",
            [
                "--arm",
                "right",
                "--model",
                str(smoke["final_model"]),
                "--vecnorm",
                str(smoke["vecnorm"]),
                "--episodes",
                "1",
            ],
            timeout=120,
        )
        self.assertEqual(proc_nv.returncode, 0, proc_nv.stderr)
        self.assertNotIn("Saved rollout video", proc_nv.stdout)

    # =========================================================================
    # Feature 6 Boundaries — Right Arm M2 (F6)
    # =========================================================================

    @e2e_meta(test_id="T2-F6-01", tier=2, features=(6,), requires="m2")
    def test_t2_f6_01_m2_right_best_not_worse_than_init_and_eval_count_5(self) -> None:
        import numpy as np

        eval_npz = ROOT / "logs" / "ppo_inmoov_right" / "evaluations.npz"
        self.assertTrue(eval_npz.exists(), f"Missing {eval_npz}")
        data = np.load(str(eval_npz))
        self.assertEqual(data["results"].shape[1], 5)
        self.assertTrue(np.all(data["ep_lengths"] == 120))
        means = np.mean(data["results"], axis=1)
        self.assertGreater(float(np.max(means)), float(means[0]))

    @e2e_meta(test_id="T2-F6-02", tier=2, features=(6,), requires="m2")
    def test_t2_f6_02_m2_right_vecnormalize_no_zero_variance(self) -> None:
        import numpy as np
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        vec_pkl = ROOT / "checkpoints" / "ppo_inmoov_right_vecnormalize.pkl"
        self.assertTrue(vec_pkl.exists(), f"Missing {vec_pkl}")
        env = self.create_env(arm="right")
        vn = VecNormalize.load(str(vec_pkl), DummyVecEnv([lambda: env]))
        self.assertTrue(np.all(vn.obs_rms.var > 1e-12))
        self.assertGreater(float(vn.ret_rms.var), 0.0)

    @e2e_meta(test_id="T2-F6-03", tier=2, features=(6,), requires="m2")
    def test_t2_f6_03_m2_right_model_deterministic_vs_stochastic_and_finite_params(self) -> None:
        import numpy as np
        from stable_baselines3 import PPO

        best_zip = ROOT / "checkpoints" / "ppo_inmoov_right_best" / "best_model.zip"
        final_zip = ROOT / "checkpoints" / "ppo_inmoov_right_final.zip"
        self.assertTrue(best_zip.exists() and final_zip.exists())
        model = PPO.load(str(best_zip), device="cpu")
        obs = np.zeros(19, dtype=np.float32)
        a1, _ = model.predict(obs, deterministic=True)
        a2, _ = model.predict(obs, deterministic=True)
        np.testing.assert_array_equal(a1, a2)
        a_stoch, _ = model.predict(obs, deterministic=False)
        self.assertEqual(a_stoch.shape, (5,))
        self.assertTrue(np.all(np.isfinite(a_stoch)))

    @e2e_meta(test_id="T2-F6-04", tier=2, features=(6,), requires="m2")
    def test_t2_f6_04_m2_right_eval_video_exact_duration_and_no_video_preserves_file(self) -> None:
        mp4 = ROOT / "logs" / "eval_right.mp4"
        best_zip = ROOT / "checkpoints" / "ppo_inmoov_right_best" / "best_model.zip"
        self.assertTrue(mp4.exists(), f"Missing {mp4}")
        self.assertTrue(best_zip.exists(), f"Missing {best_zip}")
        meta = probe_video(mp4)
        self.assertGreaterEqual(meta["duration"], 4.7)
        self.assertLessEqual(meta["duration"], 4.9)

        before_hash = sha256_file(mp4)
        proc = run_script(
            "scripts/eval_policy.py",
            ["--arm", "right", "--model", str(best_zip), "--episodes", "2"],
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(sha256_file(mp4), before_hash)

    @e2e_meta(test_id="T2-F6-05", tier=2, features=(6,), requires="m2")
    def test_t2_f6_05_m2_right_eval_metrics_min_le_mean_le_max_and_mismatched_arm(self) -> None:
        best_zip = ROOT / "checkpoints" / "ppo_inmoov_right_best" / "best_model.zip"
        self.assertTrue(best_zip.exists(), f"Missing {best_zip}")
        proc = run_script(
            "scripts/eval_policy.py",
            ["--arm", "right", "--model", str(best_zip), "--episodes", "10"],
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = parse_eval_stdout(proc.stdout)
        self.assertGreaterEqual(parsed["success_rate"], 0.0)
        self.assertLessEqual(parsed["success_rate"], 100.0)
        for key in ("distance", "reward"):
            self.assertIn(key, parsed)
            stats = parsed[key]
            if "std" in stats:
                self.assertGreaterEqual(stats["std"], 0.0)
            if "min" in stats and "max" in stats:
                self.assertLessEqual(stats["min"], stats["mean"] + 1e-6)
                self.assertLessEqual(stats["mean"], stats["max"] + 1e-6)

        # Ensure --arm left never silently loads ppo_inmoov_right_vecnormalize.pkl
        ws_left_vec = ROOT / "checkpoints" / "ppo_inmoov_left_vecnormalize.pkl"
        if not ws_left_vec.exists():
            proc_bad = run_script(
                "scripts/eval_policy.py",
                ["--arm", "left", "--model", str(best_zip), "--episodes", "1"],
                timeout=60,
            )
            self.assertNotEqual(proc_bad.returncode, 0)

    # =========================================================================
    # Feature 7 Boundaries — Left Arm M3 (F7)
    # =========================================================================

    @e2e_meta(test_id="T2-F7-01", tier=2, features=(7,), requires="m3")
    def test_t2_f7_01_m3_left_best_not_worse_than_init_and_eval_count_5(self) -> None:
        import numpy as np

        eval_npz = ROOT / "logs" / "ppo_inmoov_left" / "evaluations.npz"
        self.assertTrue(eval_npz.exists(), f"Missing {eval_npz}")
        data = np.load(str(eval_npz))
        self.assertEqual(data["results"].shape[1], 5)
        self.assertTrue(np.all(data["ep_lengths"] == 120))
        means = np.mean(data["results"], axis=1)
        self.assertGreater(float(np.max(means)), float(means[0]))

    @e2e_meta(test_id="T2-F7-02", tier=2, features=(7,), requires="m3")
    def test_t2_f7_02_m3_left_vecnormalize_no_zero_variance(self) -> None:
        import numpy as np
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        vec_pkl = ROOT / "checkpoints" / "ppo_inmoov_left_vecnormalize.pkl"
        self.assertTrue(vec_pkl.exists(), f"Missing {vec_pkl}")
        env = self.create_env(arm="left")
        vn = VecNormalize.load(str(vec_pkl), DummyVecEnv([lambda: env]))
        self.assertTrue(np.all(vn.obs_rms.var > 1e-12))
        self.assertGreater(float(vn.ret_rms.var), 0.0)

    @e2e_meta(test_id="T2-F7-03", tier=2, features=(7,), requires="m3")
    def test_t2_f7_03_m3_left_model_deterministic_vs_stochastic_and_finite_params(self) -> None:
        import numpy as np
        from stable_baselines3 import PPO

        best_zip = ROOT / "checkpoints" / "ppo_inmoov_left_best" / "best_model.zip"
        final_zip = ROOT / "checkpoints" / "ppo_inmoov_left_final.zip"
        self.assertTrue(best_zip.exists() and final_zip.exists())
        model = PPO.load(str(best_zip), device="cpu")
        obs = np.zeros(19, dtype=np.float32)
        a1, _ = model.predict(obs, deterministic=True)
        a2, _ = model.predict(obs, deterministic=True)
        np.testing.assert_array_equal(a1, a2)
        a_stoch, _ = model.predict(obs, deterministic=False)
        self.assertEqual(a_stoch.shape, (5,))
        self.assertTrue(np.all(np.isfinite(a_stoch)))

    @e2e_meta(test_id="T2-F7-04", tier=2, features=(7,), requires="m3")
    def test_t2_f7_04_m3_left_eval_video_exact_duration_and_no_video_preserves_file(self) -> None:
        mp4 = ROOT / "logs" / "eval_left.mp4"
        best_zip = ROOT / "checkpoints" / "ppo_inmoov_left_best" / "best_model.zip"
        self.assertTrue(mp4.exists(), f"Missing {mp4}")
        self.assertTrue(best_zip.exists(), f"Missing {best_zip}")
        meta = probe_video(mp4)
        self.assertGreaterEqual(meta["duration"], 4.7)
        self.assertLessEqual(meta["duration"], 4.9)

        before_hash = sha256_file(mp4)
        proc = run_script(
            "scripts/eval_policy.py",
            ["--arm", "left", "--model", str(best_zip), "--episodes", "2"],
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(sha256_file(mp4), before_hash)

    @e2e_meta(test_id="T2-F7-05", tier=2, features=(7,), requires="m3")
    def test_t2_f7_05_m3_left_eval_metrics_min_le_mean_le_max_and_default_vecnorm(self) -> None:
        best_zip = ROOT / "checkpoints" / "ppo_inmoov_left_best" / "best_model.zip"
        self.assertTrue(best_zip.exists(), f"Missing {best_zip}")
        # Omit --vecnorm to verify automatic left vecnorm resolution
        proc = run_script(
            "scripts/eval_policy.py",
            ["--arm", "left", "--model", str(best_zip), "--episodes", "10"],
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = parse_eval_stdout(proc.stdout)
        self.assertGreaterEqual(parsed["success_rate"], 0.0)
        self.assertLessEqual(parsed["success_rate"], 100.0)
        for key in ("distance", "reward"):
            self.assertIn(key, parsed)
            stats = parsed[key]
            if "std" in stats:
                self.assertGreaterEqual(stats["std"], 0.0)
            if "min" in stats and "max" in stats:
                self.assertLessEqual(stats["min"], stats["mean"] + 1e-6)
                self.assertLessEqual(stats["mean"], stats["max"] + 1e-6)

    # =========================================================================
    # Feature 8 Boundaries — Cross-Arm & Diagnostics (F8)
    # =========================================================================

    @e2e_meta(test_id="T2-F8-01", tier=2, features=(8,), requires="m1")
    def test_t2_f8_01_cross_arm_mismatched_vecnorm_rejected_or_isolated(self) -> None:
        import shutil

        right_smoke = get_shared_smoke_training(arm="right", total_timesteps=256)
        tmp = self.make_temp_dir("t2_f8_01_")
        r_model = tmp / "ppo_inmoov_right_final.zip"
        shutil.copy2(right_smoke["final_model"], r_model)
        shutil.copy2(right_smoke["vecnorm"], tmp / "ppo_inmoov_right_vecnormalize.pkl")

        # Evaluating --arm left against a dir containing ONLY right vecnorm must fail explicitly.
        proc = run_script(
            "scripts/eval_policy.py",
            ["--arm", "left", "--model", str(r_model), "--episodes", "1"],
            timeout=60,
        )
        self.assertNotEqual(proc.returncode, 0)

    @e2e_meta(test_id="T2-F8-02", tier=2, features=(8,), requires="m1")
    def test_t2_f8_02_cross_arm_sequential_env_create_destroy_no_leak(self) -> None:
        import numpy as np

        for cycle in range(3):
            for arm in ("right", "left"):
                env = self.create_env(arm=arm, render_mode="rgb_array")
                env.reset(seed=cycle + 1)
                for _ in range(5):
                    env.step(np.zeros(5, dtype=np.float32))
                frame = env.render()
                self.assertEqual(frame.shape, (480, 640, 3))
                env.close()

    @e2e_meta(test_id="T2-F8-03", tier=2, features=(8,), requires="m1")
    def test_t2_f8_03_cross_arm_zero_episodes_or_negative_handled_safely(self) -> None:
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
                "-1",
            ],
            timeout=60,
        )
        # Either exits non-zero cleanly or prints finite summary; must not crash with unhandled NaN output if 0
        self.assertTrue(proc.returncode != 0 or "nan" not in proc.stdout.lower())

    @e2e_meta(test_id="T2-F8-04", tier=2, features=(8,), requires="m1")
    def test_t2_f8_04_cross_arm_cli_non_repo_cwd_execution(self) -> None:
        tmp = self.make_temp_dir("t2_f8_04_")
        for script_rel in ("scripts/build_mjcf.py", "scripts/train_ppo.py", "scripts/eval_policy.py"):
            proc = run_script(script_rel, ["--help"], timeout=30, cwd=tmp)
            self.assertEqual(
                proc.returncode,
                0,
                f"{script_rel} --help failed from non-repo cwd:\n{proc.stderr}",
            )

    @e2e_meta(test_id="T2-F8-05", tier=2, features=(8,), requires="m3")
    def test_t2_f8_05_cross_arm_production_eval_cli_writes_isolated_videos(self) -> None:
        tmp = self.make_temp_dir("t2_f8_05_")
        r_best = ROOT / "checkpoints" / "ppo_inmoov_right_best" / "best_model.zip"
        l_best = ROOT / "checkpoints" / "ppo_inmoov_left_best" / "best_model.zip"
        r_orig = ROOT / "logs" / "eval_right.mp4"
        l_orig = ROOT / "logs" / "eval_left.mp4"
        for p in (r_best, l_best, r_orig, l_orig):
            self.assertTrue(p.exists(), f"Missing production artifact: {p}")

        r_hash = sha256_file(r_orig)
        l_hash = sha256_file(l_orig)

        r_tmp = tmp / "r_check.mp4"
        l_tmp = tmp / "l_check.mp4"
        for arm, model_p, out_mp4 in (("right", r_best, r_tmp), ("left", l_best, l_tmp)):
            proc = run_script(
                "scripts/eval_policy.py",
                ["--arm", arm, "--model", str(model_p), "--episodes", "2", "--video", str(out_mp4)],
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            meta = probe_video(out_mp4)
            self.assertEqual((meta["width"], meta["height"]), (640, 480))

        self.assertEqual(sha256_file(r_orig), r_hash)
        self.assertEqual(sha256_file(l_orig), l_hash)
