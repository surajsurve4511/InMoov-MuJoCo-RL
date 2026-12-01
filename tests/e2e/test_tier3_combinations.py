"""Tier 3 E2E Tests: Cross-Feature Combinations (14 tests — 28/28 pairwise F1–F8)."""

from __future__ import annotations

import math

from tests.e2e.helpers import (
    ARM_JOINTS,
    DEFAULT_XML,
    E2ETestCase,
    ROOT,
    e2e_meta,
    get_shared_smoke_training,
    parse_eval_stdout,
    probe_video,
    read_tb_scalars,
    run_script,
    sha256_file,
)


class TestTier3Combinations(E2ETestCase):
    """14 cross-feature integration tests covering all 28/28 pairs of F1–F8."""

    @e2e_meta(test_id="T3-01", tier=3, features=(1, 2), requires="m1")
    def test_t3_01_f1_f2_fresh_mjcf_into_env_oracle_closed_loop(self) -> None:
        import numpy as np

        tmp = self.make_temp_dir("t3_01_")
        xml_path = tmp / "fresh_inmoov.xml"
        proc = run_script("scripts/build_mjcf.py", ["--out", str(xml_path)], timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)

        for arm in ("right", "left"):
            env = self.create_env(model_path=xml_path, arm=arm)
            rng = np.random.default_rng(301)
            q_goal = rng.uniform(
                env.joint_low + 0.1 * (env.joint_high - env.joint_low),
                env.joint_high - 0.1 * (env.joint_high - env.joint_low),
            )
            env.reset(seed=301)
            env.data.qpos[env.qpos_ids] = q_goal
            import mujoco

            mujoco.mj_kinematics(env.model, env.data)
            env._target_pos = env.data.site_xpos[env.site_id].copy()
            env.data.mocap_pos[env.target_mocap_id] = env._target_pos

            # Reset joint pos near home and drive with proportional delta actions
            q_init = np.clip(np.zeros(5), env.joint_low, env.joint_high)
            env.data.qpos[env.qpos_ids] = q_init
            env.data.qvel[:] = 0.0
            env._ctrl_target = q_init.copy()
            env.data.ctrl[env.act_ids] = env._ctrl_target
            mujoco.mj_forward(env.model, env.data)

            final_dist = float("inf")
            for _ in range(120):
                err = q_goal - env._ctrl_target
                act = np.clip(err / env.action_scale, -1.0, 1.0).astype(np.float32)
                _, _, _, _, info = env.step(act)
                final_dist = info["distance"]
            self.assertLess(
                final_dist,
                0.035,
                f"Closed-loop oracle on fresh MJCF failed for {arm} arm: dist={final_dist:.4f} m",
            )

    @e2e_meta(test_id="T3-02", tier=3, features=(1, 4), requires="m1")
    def test_t3_02_f1_f4_mjcf_stability_across_ppo_rollout(self) -> None:
        import numpy as np
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        tmp = self.make_temp_dir("t3_02_")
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
                "101",
                "--save-dir",
                str(save_dir),
                "--log-dir",
                str(log_dir),
            ],
            timeout=180,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        scalars = read_tb_scalars(log_dir)
        self.assertTrue(scalars)
        for pts in scalars.values():
            for _, val in pts:
                self.assertTrue(math.isfinite(val))

        env = self.create_env(arm="right")
        vn = VecNormalize.load(
            str(save_dir / "ppo_inmoov_right_vecnormalize.pkl"), DummyVecEnv([lambda: env])
        )
        self.assertTrue(np.all(np.isfinite(vn.obs_rms.mean)))
        self.assertTrue(np.all(np.isfinite(vn.obs_rms.var)))

    @e2e_meta(test_id="T3-03", tier=3, features=(1, 2, 3), requires="m1")
    def test_t3_03_f1_f2_f3_fresh_mjcf_env_step_and_render(self) -> None:
        import numpy as np

        tmp = self.make_temp_dir("t3_03_")
        xml_path = tmp / "render_test.xml"
        proc = run_script("scripts/build_mjcf.py", ["--out", str(xml_path)], timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)

        for arm in ("right", "left"):
            env = self.create_env(model_path=xml_path, arm=arm, render_mode="rgb_array")
            env.reset(seed=303)
            f0 = env.render().copy()
            for _ in range(12):
                _, _, _, _, info = env.step(np.array([0.8, -0.6, 0.5, -0.5, 0.3], dtype=np.float32))
                self.assertTrue(math.isfinite(info["distance"]))
            f1 = env.render().copy()
            self.assertEqual(f1.shape, (480, 640, 3))
            diff = float(np.mean(np.abs(f1.astype(np.float32) - f0.astype(np.float32))))
            self.assertGreater(diff, 0.3)

    @e2e_meta(test_id="T3-04", tier=3, features=(2, 4), requires="m1")
    def test_t3_04_f2_f4_subproc_vecnorm_obs_distribution(self) -> None:
        import numpy as np
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        tmp = self.make_temp_dir("t3_04_")
        save_dir = tmp / "ckpt"
        log_dir = tmp / "logs"
        proc = run_script(
            "scripts/train_ppo.py",
            [
                "--arm",
                "right",
                "--n-envs",
                "2",
                "--total-timesteps",
                "512",
                "--seed",
                "304",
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
        vn.training = False
        obs, _ = env.reset(seed=5)
        norm_obs = vn.normalize_obs(obs)
        self.assertEqual(norm_obs.shape, (19,))
        self.assertTrue(np.all(np.isfinite(norm_obs)))
        self.assertTrue(np.all(np.abs(norm_obs) <= 10.0 + 1e-6))

    @e2e_meta(test_id="T3-05", tier=3, features=(2, 3, 4, 5), requires="m1")
    def test_t3_05_f2_f3_f4_f5_left_smoke_train_to_eval_video(self) -> None:
        tmp = self.make_temp_dir("t3_05_")
        save_dir = tmp / "ckpt"
        log_dir = tmp / "logs"
        mp4 = tmp / "left_smoke.mp4"

        p_train = run_script(
            "scripts/train_ppo.py",
            [
                "--arm",
                "left",
                "--n-envs",
                "1",
                "--total-timesteps",
                "256",
                "--seed",
                "305",
                "--save-dir",
                str(save_dir),
                "--log-dir",
                str(log_dir),
            ],
            timeout=180,
        )
        self.assertEqual(p_train.returncode, 0, p_train.stderr)

        p_eval = run_script(
            "scripts/eval_policy.py",
            [
                "--arm",
                "left",
                "--model",
                str(save_dir / "ppo_inmoov_left_final.zip"),
                "--vecnorm",
                str(save_dir / "ppo_inmoov_left_vecnormalize.pkl"),
                "--episodes",
                "2",
                "--video",
                str(mp4),
            ],
            timeout=120,
        )
        self.assertEqual(p_eval.returncode, 0, p_eval.stderr)
        parsed = parse_eval_stdout(p_eval.stdout)
        self.assertEqual(parsed.get("episodes"), 2)
        self.assertEqual(parsed.get("arm"), "left")
        meta = probe_video(mp4)
        self.assertEqual((meta["width"], meta["height"], meta["codec_name"]), (640, 480, "h264"))

    @e2e_meta(test_id="T3-06", tier=3, features=(1, 2, 3, 4, 5), requires="m1")
    def test_t3_06_f1_to_f5_eval_callback_best_to_eval_video(self) -> None:
        import numpy as np

        smoke = get_shared_smoke_training(arm="left", total_timesteps=10000)
        self.assertTrue(smoke["best_model"].exists())
        self.assertTrue(smoke["eval_npz"].exists())
        npz = np.load(str(smoke["eval_npz"]))
        self.assertTrue(np.all(np.isfinite(npz["results"])))

        tmp = self.make_temp_dir("t3_06_")
        mp4 = tmp / "best_left.mp4"
        proc = run_script(
            "scripts/eval_policy.py",
            [
                "--arm",
                "left",
                "--model",
                str(smoke["best_model"]),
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
        parsed = parse_eval_stdout(proc.stdout)
        self.assertIn("reward", parsed)
        self.assertIn("length", parsed)
        meta = probe_video(mp4)
        self.assertEqual((meta["width"], meta["height"]), (640, 480))

    @e2e_meta(test_id="T3-07", tier=3, features=(1, 5, 8), requires="m1")
    def test_t3_07_f1_f5_f8_cross_arm_eval_cli_metric_symmetry(self) -> None:
        r_smoke = get_shared_smoke_training(arm="right", total_timesteps=256)
        l_smoke = get_shared_smoke_training(arm="left", total_timesteps=256)

        results = {}
        for arm, smoke in (("right", r_smoke), ("left", l_smoke)):
            proc = run_script(
                "scripts/eval_policy.py",
                [
                    "--arm",
                    arm,
                    "--model",
                    str(smoke["final_model"]),
                    "--vecnorm",
                    str(smoke["vecnorm"]),
                    "--episodes",
                    "2",
                ],
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            results[arm] = parse_eval_stdout(proc.stdout)

        for arm in ("right", "left"):
            self.assertEqual(results[arm].get("arm"), arm)
            self.assertEqual(results[arm].get("episodes"), 2)
            self.assertIn("distance", results[arm])
            self.assertIn("reward", results[arm])
            self.assertIn("length", results[arm])

    @e2e_meta(test_id="T3-08", tier=3, features=(2, 8), requires="m1")
    def test_t3_08_f2_f8_dual_arm_env_isolation_and_parity(self) -> None:
        import numpy as np

        env_r = self.create_env(arm="right")
        env_l = self.create_env(arm="left")
        env_r.reset(seed=308)
        env_l.reset(seed=308)

        act = np.array([0.4, -0.3, 0.2, -0.2, 0.1], dtype=np.float32)
        for _ in range(20):
            obs_r, rr, _, _, ir = env_r.step(act)
            obs_l, rl, _, _, il = env_l.step(act)
            self.assertTrue(np.all(np.isfinite(obs_r)) and np.all(np.isfinite(obs_l)))
            self.assertTrue(math.isfinite(rr) and math.isfinite(rl))
            self.assertTrue(math.isfinite(ir["distance"]) and math.isfinite(il["distance"]))

        # Verify inactive arm actuators remained at neutral clamped ctrl in each env
        l_act_in_r = [env_r.model.actuator(f"act_{n}").id for n in ARM_JOINTS["left"]]
        r_act_in_l = [env_l.model.actuator(f"act_{n}").id for n in ARM_JOINTS["right"]]
        l_ctrl0 = np.clip(
            0.0,
            env_r.model.actuator_ctrlrange[l_act_in_r, 0],
            env_r.model.actuator_ctrlrange[l_act_in_r, 1],
        )
        r_ctrl0 = np.clip(
            0.0,
            env_l.model.actuator_ctrlrange[r_act_in_l, 0],
            env_l.model.actuator_ctrlrange[r_act_in_l, 1],
        )
        np.testing.assert_allclose(env_r.data.ctrl[l_act_in_r], l_ctrl0, atol=1e-7)
        np.testing.assert_allclose(env_l.data.ctrl[r_act_in_l], r_ctrl0, atol=1e-7)

    @e2e_meta(test_id="T3-09", tier=3, features=(3, 8), requires="m1")
    def test_t3_09_f3_f8_dual_arm_headless_rendering_parity(self) -> None:
        import numpy as np

        frames = {}
        for arm in ("right", "left"):
            env = self.create_env(arm=arm, render_mode="rgb_array")
            env.reset(seed=309)
            f0 = env.render().copy()
            for _ in range(10):
                env.step(np.array([0.6, -0.6, 0.4, -0.4, 0.2], dtype=np.float32))
            f1 = env.render().copy()
            self.assertEqual(f1.shape, (480, 640, 3))
            self.assertEqual(f1.dtype, np.uint8)
            self.assertGreater(float(np.mean(np.abs(f1.astype(np.float32) - f0.astype(np.float32)))), 0.2)
            frames[arm] = f1
            env.close()

        self.assertFalse(np.array_equal(frames["right"], frames["left"]))

    @e2e_meta(test_id="T3-10", tier=3, features=(4, 8), requires="m1")
    def test_t3_10_f4_f8_sequential_train_same_dirs_no_overwrite(self) -> None:
        tmp = self.make_temp_dir("t3_10_")
        save_dir = tmp / "shared_ckpt"
        log_dir = tmp / "shared_logs"

        for arm in ("right", "left"):
            proc = run_script(
                "scripts/train_ppo.py",
                [
                    "--arm",
                    arm,
                    "--n-envs",
                    "1",
                    "--total-timesteps",
                    "256",
                    "--seed",
                    "310",
                    "--save-dir",
                    str(save_dir),
                    "--log-dir",
                    str(log_dir),
                ],
                timeout=180,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

        r_zip = save_dir / "ppo_inmoov_right_final.zip"
        l_zip = save_dir / "ppo_inmoov_left_final.zip"
        r_vec = save_dir / "ppo_inmoov_right_vecnormalize.pkl"
        l_vec = save_dir / "ppo_inmoov_left_vecnormalize.pkl"
        for p in (r_zip, l_zip, r_vec, l_vec):
            self.assertTrue(p.exists(), f"Missing {p}")
        self.assertNotEqual(sha256_file(r_zip), sha256_file(l_zip))
        self.assertNotEqual(sha256_file(r_vec), sha256_file(l_vec))
        self.assertTrue(list(log_dir.glob("ppo_inmoov_right_*/events.out.tfevents.*")))
        self.assertTrue(list(log_dir.glob("ppo_inmoov_left_*/events.out.tfevents.*")))

    @e2e_meta(test_id="T3-11", tier=3, features=(3, 4, 5, 6), requires="m2")
    def test_t3_11_f3_f4_f5_f6_right_train_eval_video_consistency(self) -> None:
        import numpy as np

        eval_npz = ROOT / "logs" / "ppo_inmoov_right" / "evaluations.npz"
        best_zip = ROOT / "checkpoints" / "ppo_inmoov_right_best" / "best_model.zip"
        mp4 = ROOT / "logs" / "eval_right.mp4"
        for p in (eval_npz, best_zip, mp4):
            self.assertTrue(p.exists(), f"Missing M2 artifact: {p}")

        data = np.load(str(eval_npz))
        self.assertGreaterEqual(int(data["timesteps"][-1]), 290_000)

        proc = run_script(
            "scripts/eval_policy.py",
            ["--arm", "right", "--model", str(best_zip), "--episodes", "10"],
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = parse_eval_stdout(proc.stdout)
        self.assertIn("reward", parsed)
        self.assertIn("distance", parsed)

        meta = probe_video(mp4)
        self.assertEqual((meta["width"], meta["height"], meta["codec_name"]), (640, 480, "h264"))

    @e2e_meta(test_id="T3-12", tier=3, features=(2, 5, 6), requires="m2")
    def test_t3_12_f2_f5_f6_right_env_policy_rollout_bounds(self) -> None:
        import numpy as np
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        best_zip = ROOT / "checkpoints" / "ppo_inmoov_right_best" / "best_model.zip"
        vec_pkl = ROOT / "checkpoints" / "ppo_inmoov_right_vecnormalize.pkl"
        self.assertTrue(best_zip.exists() and vec_pkl.exists())

        raw_env = self.create_env(arm="right")
        vec_env = VecNormalize.load(str(vec_pkl), DummyVecEnv([lambda: raw_env]))
        vec_env.training = False
        vec_env.norm_reward = False
        model = PPO.load(str(best_zip), device="cpu")

        obs = vec_env.reset()
        inact_act_ids = [raw_env.model.actuator(f"act_{n}").id for n in ARM_JOINTS["left"]]
        inact_ctrl0 = raw_env.data.ctrl[inact_act_ids].copy()
        done = False
        last_info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, dones, infos = vec_env.step(action)
            done = bool(dones[0])
            last_info = infos[0]
            qpos = raw_env.data.qpos[raw_env.qpos_ids]
            self.assertTrue(np.all(qpos >= raw_env.joint_low - 0.1))
            self.assertTrue(np.all(qpos <= raw_env.joint_high + 0.1))
            np.testing.assert_allclose(raw_env.data.ctrl[inact_act_ids], inact_ctrl0, atol=1e-7)

        self.assertLess(float(last_info["distance"]), 0.15)

    @e2e_meta(test_id="T3-13", tier=3, features=(1, 2, 3, 4, 5, 6, 7), requires="m3")
    def test_t3_13_f1_to_f7_left_and_right_full_stack_consistency(self) -> None:
        import mujoco
        import numpy as np

        model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML))
        self.assertEqual(model.nu, 10)

        for arm in ("right", "left"):
            eval_npz = ROOT / "logs" / f"ppo_inmoov_{arm}" / "evaluations.npz"
            best_zip = ROOT / "checkpoints" / f"ppo_inmoov_{arm}_best" / "best_model.zip"
            mp4 = ROOT / "logs" / f"eval_{arm}.mp4"
            for p in (eval_npz, best_zip, mp4):
                self.assertTrue(p.exists(), f"Missing {arm} artifact: {p}")

            data = np.load(str(eval_npz))
            self.assertGreaterEqual(int(data["timesteps"][-1]), 290_000)
            meta = probe_video(mp4)
            self.assertEqual((meta["width"], meta["height"]), (640, 480))

        # Run live 5-ep eval on left best_model using InMoovReachEnv contract
        l_best = ROOT / "checkpoints" / "ppo_inmoov_left_best" / "best_model.zip"
        proc = run_script(
            "scripts/eval_policy.py",
            ["--arm", "left", "--model", str(l_best), "--episodes", "5"],
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = parse_eval_stdout(proc.stdout)
        self.assertLess(parsed["distance"]["mean"], 0.15)

    @e2e_meta(test_id="T3-14", tier=3, features=(1, 4, 5, 6, 7, 8), requires="m3")
    def test_t3_14_f1_f4_f5_f6_f7_f8_cross_arm_and_layout_alignment(self) -> None:
        import numpy as np

        for arm in ("right", "left"):
            best = ROOT / "checkpoints" / f"ppo_inmoov_{arm}_best" / "best_model.zip"
            final = ROOT / "checkpoints" / f"ppo_inmoov_{arm}_final.zip"
            vec = ROOT / "checkpoints" / f"ppo_inmoov_{arm}_vecnormalize.pkl"
            eval_npz = ROOT / "logs" / f"ppo_inmoov_{arm}" / "evaluations.npz"
            mp4 = ROOT / "logs" / f"eval_{arm}.mp4"
            for p in (best, final, vec, eval_npz, mp4):
                self.assertTrue(p.exists(), f"Missing {arm} production file: {p}")

        r_npz = np.load(str(ROOT / "logs" / "ppo_inmoov_right" / "evaluations.npz"))
        l_npz = np.load(str(ROOT / "logs" / "ppo_inmoov_left" / "evaluations.npz"))
        self.assertFalse(np.array_equal(r_npz["results"], l_npz["results"]))

        mr = probe_video(ROOT / "logs" / "eval_right.mp4")
        ml = probe_video(ROOT / "logs" / "eval_left.mp4")
        self.assertEqual(
            (mr["codec_name"], mr["width"], mr["height"], mr["r_frame_rate"]),
            (ml["codec_name"], ml["width"], ml["height"], ml["r_frame_rate"]),
        )
