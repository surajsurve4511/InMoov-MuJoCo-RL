"""Tier 4 E2E Tests: Real-World Application Scenarios (6 scenarios)."""

from __future__ import annotations

import math

from tests.e2e.helpers import (
    DEFAULT_XML,
    E2ETestCase,
    ROOT,
    check_model_weights_finite,
    e2e_meta,
    get_process_max_rss_mb,
    get_shared_smoke_training,
    parse_eval_stdout,
    probe_video,
    run_script,
    sha256_file,
)


class TestTier4Scenarios(E2ETestCase):
    """6 full end-to-end user workflow scenarios."""

    @e2e_meta(test_id="T4-01", tier=4, features=(1, 2, 3, 4, 5), requires="m1")
    def test_t4_01_scenario_r1_cold_start_full_pipeline_smoke(self) -> None:
        from gymnasium.utils.env_checker import check_env

        tmp = self.make_temp_dir("t4_01_")
        xml_path = tmp / "reach_r1.xml"
        save_dir = tmp / "ckpt"
        log_dir = tmp / "logs"
        mp4_path = tmp / "r1_smoke.mp4"

        ws_xml_hash = sha256_file(DEFAULT_XML)

        # 1. Build MJCF into temp dir
        p_build = run_script("scripts/build_mjcf.py", ["--out", str(xml_path)], timeout=120)
        self.assertEqual(p_build.returncode, 0, p_build.stderr)
        self.assertTrue(xml_path.exists())

        # 2. Check InMoovReachEnv on fresh MJCF
        env = self.create_env(model_path=xml_path, arm="right", render_mode="rgb_array")
        check_env(env, skip_render_check=True)
        frame = env.render()
        self.assertEqual(frame.shape, (480, 640, 3))
        env.close()

        # 3. Short SubprocVecEnv training smoke run
        p_train = run_script(
            "scripts/train_ppo.py",
            [
                "--arm",
                "right",
                "--n-envs",
                "2",
                "--total-timesteps",
                "512",
                "--seed",
                "401",
                "--save-dir",
                str(save_dir),
                "--log-dir",
                str(log_dir),
            ],
            timeout=180,
        )
        self.assertEqual(p_train.returncode, 0, p_train.stderr)

        # 4. Evaluate + write MP4 + ffprobe verify
        p_eval = run_script(
            "scripts/eval_policy.py",
            [
                "--arm",
                "right",
                "--model",
                str(save_dir / "ppo_inmoov_right_final.zip"),
                "--vecnorm",
                str(save_dir / "ppo_inmoov_right_vecnormalize.pkl"),
                "--episodes",
                "2",
                "--video",
                str(mp4_path),
            ],
            timeout=120,
        )
        self.assertEqual(p_eval.returncode, 0, p_eval.stderr)
        parsed = parse_eval_stdout(p_eval.stdout)
        self.assertIn("reward", parsed)
        self.assertIn("distance", parsed)
        self.assertIn("length", parsed)

        meta = probe_video(mp4_path)
        self.assertEqual((meta["width"], meta["height"], meta["codec_name"]), (640, 480, "h264"))
        self.assertEqual(sha256_file(DEFAULT_XML), ws_xml_hash)

    @e2e_meta(test_id="T4-02", tier=4, features=(1, 4, 5, 6), requires="m2")
    def test_t4_02_scenario_r2_r3_right_arm_production_acceptance(self) -> None:
        import imageio.v2 as imageio
        import numpy as np

        best_zip = ROOT / "checkpoints" / "ppo_inmoov_right_best" / "best_model.zip"
        final_zip = ROOT / "checkpoints" / "ppo_inmoov_right_final.zip"
        vec_pkl = ROOT / "checkpoints" / "ppo_inmoov_right_vecnormalize.pkl"
        eval_npz = ROOT / "logs" / "ppo_inmoov_right" / "evaluations.npz"
        mp4 = ROOT / "logs" / "eval_right.mp4"
        for p in (best_zip, final_zip, vec_pkl, eval_npz, mp4):
            self.assertTrue(p.exists(), f"Missing M2 deliverable: {p}")

        check_model_weights_finite(best_zip)
        check_model_weights_finite(final_zip)
        npz = np.load(str(eval_npz))
        self.assertGreaterEqual(int(npz["timesteps"][-1]), 290_000)

        proc = run_script(
            "scripts/eval_policy.py",
            ["--arm", "right", "--model", str(best_zip), "--episodes", "10"],
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = parse_eval_stdout(proc.stdout)
        self.assertEqual(parsed.get("episodes"), 10)
        self.assertLess(parsed["distance"]["mean"], 0.15)

        meta = probe_video(mp4)
        self.assertEqual((meta["width"], meta["height"], meta["codec_name"]), (640, 480, "h264"))
        reader = imageio.get_reader(str(mp4))
        try:
            frames = [np.asarray(fr) for fr in reader]
        finally:
            reader.close()
        self.assertGreaterEqual(len(frames), 100)

    @e2e_meta(test_id="T4-03", tier=4, features=(1, 4, 5, 7), requires="m3")
    def test_t4_03_scenario_r2_r3_left_arm_production_acceptance(self) -> None:
        import imageio.v2 as imageio
        import numpy as np

        best_zip = ROOT / "checkpoints" / "ppo_inmoov_left_best" / "best_model.zip"
        final_zip = ROOT / "checkpoints" / "ppo_inmoov_left_final.zip"
        vec_pkl = ROOT / "checkpoints" / "ppo_inmoov_left_vecnormalize.pkl"
        eval_npz = ROOT / "logs" / "ppo_inmoov_left" / "evaluations.npz"
        mp4 = ROOT / "logs" / "eval_left.mp4"
        for p in (best_zip, final_zip, vec_pkl, eval_npz, mp4):
            self.assertTrue(p.exists(), f"Missing M3 deliverable: {p}")

        check_model_weights_finite(best_zip)
        check_model_weights_finite(final_zip)
        npz = np.load(str(eval_npz))
        self.assertGreaterEqual(int(npz["timesteps"][-1]), 290_000)

        proc = run_script(
            "scripts/eval_policy.py",
            ["--arm", "left", "--model", str(best_zip), "--episodes", "10"],
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = parse_eval_stdout(proc.stdout)
        self.assertEqual(parsed.get("episodes"), 10)
        self.assertLess(parsed["distance"]["mean"], 0.15)

        meta = probe_video(mp4)
        self.assertEqual((meta["width"], meta["height"], meta["codec_name"]), (640, 480, "h264"))
        reader = imageio.get_reader(str(mp4))
        try:
            frames = [np.asarray(fr) for fr in reader]
        finally:
            reader.close()
        self.assertGreaterEqual(len(frames), 100)

    @e2e_meta(test_id="T4-04", tier=4, features=(5, 6, 7, 8), requires="m3")
    def test_t4_04_scenario_dual_arm_sequential_parity(self) -> None:
        results = {}
        for arm in ("right", "left"):
            best_zip = ROOT / "checkpoints" / f"ppo_inmoov_{arm}_best" / "best_model.zip"
            self.assertTrue(best_zip.exists(), f"Missing {best_zip}")
            proc = run_script(
                "scripts/eval_policy.py",
                ["--arm", arm, "--model", str(best_zip), "--episodes", "10"],
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            results[arm] = parse_eval_stdout(proc.stdout)

        self.assertLess(results["right"]["distance"]["mean"], 0.15)
        self.assertLess(results["left"]["distance"]["mean"], 0.15)
        self.assertLess(get_process_max_rss_mb(), 2400.0)

        mr = probe_video(ROOT / "logs" / "eval_right.mp4")
        ml = probe_video(ROOT / "logs" / "eval_left.mp4")
        self.assertEqual((mr["width"], mr["height"], mr["r_frame_rate"]), (ml["width"], ml["height"], ml["r_frame_rate"]))

    @e2e_meta(test_id="T4-05", tier=4, features=(2, 6, 7, 8), requires="m3")
    def test_t4_05_scenario_multi_episode_reaching_competence_demo(self) -> None:
        import numpy as np
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        for arm in ("right", "left"):
            best_zip = ROOT / "checkpoints" / f"ppo_inmoov_{arm}_best" / "best_model.zip"
            vec_pkl = ROOT / "checkpoints" / f"ppo_inmoov_{arm}_vecnormalize.pkl"
            self.assertTrue(best_zip.exists() and vec_pkl.exists())

            raw_env = self.create_env(arm=arm)
            vec_env = VecNormalize.load(str(vec_pkl), DummyVecEnv([lambda: raw_env]))
            vec_env.training = False
            vec_env.norm_reward = False
            model = PPO.load(str(best_zip), device="cpu")

            init_dists = []
            final_dists = []
            for _ in range(10):
                obs = vec_env.reset()
                d0 = float(np.linalg.norm(raw_env._target_pos - raw_env.data.site_xpos[raw_env.site_id]))
                init_dists.append(d0)
                done = False
                last_info = {}
                while not done:
                    act, _ = model.predict(obs, deterministic=True)
                    obs, _, dones, infos = vec_env.step(act)
                    done = bool(dones[0])
                    last_info = infos[0]
                final_dists.append(float(last_info["distance"]))

            mean_init = float(np.mean(init_dists))
            mean_final = float(np.mean(final_dists))
            self.assertLess(
                mean_final,
                mean_init * 0.5,
                f"{arm} arm did not reduce distance significantly ({mean_init:.4f} -> {mean_final:.4f})",
            )
            self.assertLess(float(np.min(final_dists)), 0.10)

    @e2e_meta(test_id="T4-06", tier=4, features=(1, 4, 5, 8), requires="m1")
    def test_t4_06_scenario_operator_failure_diagnostics(self) -> None:
        tmp = self.make_temp_dir("t4_06_")
        smoke = get_shared_smoke_training(arm="right", total_timesteps=256)
        ws_xml_hash = sha256_file(DEFAULT_XML)

        # 1. Invalid --ws-src to build_mjcf.py
        p1 = run_script(
            "scripts/build_mjcf.py",
            ["--ws-src", str(tmp / "bad_ws"), "--out", str(tmp / "out.xml")],
            timeout=30,
        )
        self.assertNotEqual(p1.returncode, 0)
        self.assertFalse((tmp / "out.xml").exists())

        # 2. Missing --model to eval_policy.py
        p2 = run_script(
            "scripts/eval_policy.py",
            ["--arm", "right", "--model", str(tmp / "no_model.zip")],
            timeout=30,
        )
        self.assertNotEqual(p2.returncode, 0)

        # 3. Missing --vecnorm to eval_policy.py
        p3 = run_script(
            "scripts/eval_policy.py",
            [
                "--arm",
                "right",
                "--model",
                str(smoke["final_model"]),
                "--vecnorm",
                str(tmp / "no_vec.pkl"),
            ],
            timeout=30,
        )
        self.assertNotEqual(p3.returncode, 0)

        # 4. Invalid --arm to train_ppo.py
        p4 = run_script("scripts/train_ppo.py", ["--arm", "middle"], timeout=30)
        self.assertEqual(p4.returncode, 2)

        self.assertEqual(sha256_file(DEFAULT_XML), ws_xml_hash)
