"""Shared helpers, metadata decorators, and resource-safe utilities for E2E tests.

IMPORTANT: Heavy dependencies (mujoco, torch, stable_baselines3, gymnasium, numpy,
imageio, tensorboard) are imported lazily inside functions/methods so that
`run_e2e.py --dry-run` remains lightweight (~40 MB RSS) and safe during active
training runs.
"""

from __future__ import annotations

import atexit
import functools
import gc
import hashlib
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
VENV_PYTHON = ROOT / ".venv" / "bin" / "python"
DEFAULT_XML = ROOT / "models" / "inmoov_reach.xml"
DEFAULT_WS_SRC = Path("/home/suraj/Suraj/MY_OS/MCAD/inmoov_ros2_ws/src")

FEATURE_NAMES = {
    1: "MJCF Physics & Model Generation",
    2: "InMoovReachEnv Stepping, Reset & Isolation",
    3: "Headless Rendering & Camera Framing",
    4: "train_ppo.py CLI, Threading & Artifacts",
    5: "eval_policy.py CLI, Defaults, Metrics & Video",
    6: "Full PPO Training & Eval + Video (Right Arm M2)",
    7: "Full PPO Training & Eval + Video (Left Arm M3)",
    8: "Cross-Arm Consistency, Isolation & Diagnostics",
}

ARM_JOINTS = {
    "right": [
        "r_shoulder_out_joint",
        "r_shoulder_lift_joint",
        "r_upper_arm_roll_joint",
        "r_elbow_flex_joint",
        "r_wrist_roll_joint",
    ],
    "left": [
        "l_shoulder_out_joint",
        "l_shoulder_lift_joint",
        "l_upper_arm_roll_joint",
        "l_elbow_flex_joint",
        "l_wrist_roll_joint",
    ],
}
ALL_ARM_JOINTS = ARM_JOINTS["right"] + ARM_JOINTS["left"]

_SESSION_SMOKE_ROOT: Path | None = None
_SMOKE_CACHE: dict[tuple[str, int], dict[str, Path]] = {}


def _cleanup_session_smoke() -> None:
    global _SESSION_SMOKE_ROOT
    if _SESSION_SMOKE_ROOT is not None and _SESSION_SMOKE_ROOT.exists():
        shutil.rmtree(_SESSION_SMOKE_ROOT, ignore_errors=True)
    _SESSION_SMOKE_ROOT = None
    _SMOKE_CACHE.clear()


atexit.register(_cleanup_session_smoke)


def e2e_meta(
    *,
    test_id: str,
    tier: int,
    features: tuple[int, ...],
    requires: str = "m1",
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Attach E2E tier, feature tuple, ID, and milestone requirement metadata."""
    if tier not in (1, 2, 3, 4):
        raise ValueError(f"Invalid tier: {tier}")
    if requires not in ("m1", "m2", "m3"):
        raise ValueError(f"Invalid requires: {requires}")
    if not features or any(f not in FEATURE_NAMES for f in features):
        raise ValueError(f"Invalid features: {features}")

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        func._e2e_id = test_id  # type: ignore[attr-defined]
        func._e2e_tier = tier  # type: ignore[attr-defined]
        func._e2e_features = tuple(features)  # type: ignore[attr-defined]
        func._e2e_requires = requires  # type: ignore[attr-defined]
        return func

    return decorator


def ensure_repo_on_syspath() -> None:
    root_str = str(ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def build_subprocess_env(overrides: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    # Never use osmesa (crashes in this environment); default to egl if unset.
    if not env.get("MUJOCO_GL") or env.get("MUJOCO_GL") == "osmesa":
        env["MUJOCO_GL"] = "egl"
    if overrides:
        env.update(overrides)
    return env


def run_script(
    script_rel: str,
    args: list[str] | None = None,
    *,
    timeout: int = 120,
    cwd: Path | None = None,
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a repository script using .venv/bin/python."""
    script_path = ROOT / script_rel
    cmd = [str(VENV_PYTHON), str(script_path)] + (args or [])
    return subprocess.run(
        cmd,
        cwd=str(cwd or ROOT),
        env=build_subprocess_env(env_overrides),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def run_python_code(
    code: str,
    *,
    timeout: int = 60,
    cwd: Path | None = None,
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run inline Python snippet using .venv/bin/python."""
    return subprocess.run(
        [str(VENV_PYTHON), "-c", code],
        cwd=str(cwd or ROOT),
        env=build_subprocess_env(env_overrides),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def probe_video(mp4_path: Path) -> dict[str, Any]:
    """Inspect MP4 stream/format metadata via /usr/bin/ffprobe."""
    ffprobe = shutil.which("ffprobe") or "/usr/bin/ffprobe"
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-count_frames",
            "-of",
            "json",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"ffprobe failed on {mp4_path} (rc={proc.returncode}): {proc.stderr}"
        )
    data = json.loads(proc.stdout)
    streams = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
    if not streams:
        raise AssertionError(f"No video stream found in {mp4_path}: {data}")
    stream = streams[0]
    fmt = data.get("format", {})
    nb_read = stream.get("nb_read_frames") or stream.get("nb_frames")
    return {
        "codec_name": stream.get("codec_name"),
        "pix_fmt": stream.get("pix_fmt"),
        "width": int(stream.get("width", 0)),
        "height": int(stream.get("height", 0)),
        "r_frame_rate": stream.get("r_frame_rate"),
        "nb_read_frames": int(nb_read) if nb_read is not None else 0,
        "duration": float(fmt.get("duration", stream.get("duration", 0.0))),
    }


def parse_eval_stdout(stdout: str) -> dict[str, Any]:
    """Parse eval_policy.py stdout metrics into a structured dict."""
    import math

    out: dict[str, Any] = {"raw": stdout}
    m_hdr = re.search(
        r"Evaluated\s+(\d+)\s+episodes\s*\((\w+)\s+arm\)", stdout, re.IGNORECASE
    )
    if m_hdr:
        out["episodes"] = int(m_hdr.group(1))
        out["arm"] = m_hdr.group(2).lower()

    m_succ = re.search(r"Success\s+rate:\s*([+-]?\d+(?:\.\d+)?|nan|inf)%", stdout, re.I)
    if m_succ:
        val = float(m_succ.group(1))
        out["success_rate"] = val

    def _extract_stats_line(pattern: str) -> dict[str, float] | None:
        m = re.search(pattern, stdout, re.IGNORECASE)
        if not m:
            return None
        line = m.group(0)
        mean_m = re.search(r":\s*([+-]?\d+(?:\.\d+)?|nan|inf)", line, re.I)
        if not mean_m:
            return None
        stats: dict[str, float] = {"mean": float(mean_m.group(1))}
        std_m = re.search(
            r"(?:\+/-|±|std\s*[=:]?\s*)([+-]?\d+(?:\.\d+)?|nan|inf)", line, re.I
        )
        if std_m:
            stats["std"] = float(std_m.group(1))
        min_m = re.search(r"min\s*[=:]?\s*([+-]?\d+(?:\.\d+)?|nan|inf)", line, re.I)
        if min_m:
            stats["min"] = float(min_m.group(1))
        max_m = re.search(r"max\s*[=:]?\s*([+-]?\d+(?:\.\d+)?|nan|inf)", line, re.I)
        if max_m:
            stats["max"] = float(max_m.group(1))
        for k, v in stats.items():
            if not math.isfinite(v):
                raise AssertionError(f"Non-finite {k} in '{line}': {v}")
        return stats

    dist_stats = _extract_stats_line(r"Mean\s+final\s+distance[^\n]*")
    if dist_stats is not None:
        out["distance"] = dist_stats
    rew_stats = _extract_stats_line(r"Mean\s+episode\s+reward[^\n]*")
    if rew_stats is not None:
        out["reward"] = rew_stats
    len_stats = _extract_stats_line(r"Mean\s+episode\s+length[^\n]*")
    if len_stats is not None:
        out["length"] = len_stats
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_tb_scalars(log_dir: Path) -> dict[str, list[tuple[int, float]]]:
    """Read all scalar tags and (step, value) points from TensorBoard event files."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    event_files = sorted(log_dir.rglob("events.out.tfevents.*"))
    if not event_files:
        return {}
    scalars: dict[str, list[tuple[int, float]]] = {}
    for ef in event_files:
        acc = EventAccumulator(str(ef), size_guidance={"scalars": 0})
        acc.Reload()
        for tag in acc.Tags().get("scalars", []):
            pts = [(ev.step, float(ev.value)) for ev in acc.Scalars(tag)]
            scalars.setdefault(tag, []).extend(pts)
    return scalars


def get_shared_smoke_training(arm: str = "right", total_timesteps: int = 256) -> dict[str, Path]:
    """Return a cached temp smoke-training workspace for read-only consumer tests.

    Never writes to workspace checkpoints/ or logs/. Cleaned up automatically at process exit.
    """
    global _SESSION_SMOKE_ROOT
    key = (arm, total_timesteps)
    if key in _SMOKE_CACHE:
        cached = _SMOKE_CACHE[key]
        if cached["final_model"].exists() and cached["vecnorm"].exists():
            return cached

    if _SESSION_SMOKE_ROOT is None:
        _SESSION_SMOKE_ROOT = Path(tempfile.mkdtemp(prefix="inmoov_e2e_shared_"))

    sub = _SESSION_SMOKE_ROOT / f"{arm}_{total_timesteps}"
    save_dir = sub / "checkpoints"
    log_dir = sub / "logs"
    proc = run_script(
        "scripts/train_ppo.py",
        [
            "--arm",
            arm,
            "--n-envs",
            "1",
            "--total-timesteps",
            str(total_timesteps),
            "--seed",
            "42",
            "--save-dir",
            str(save_dir),
            "--log-dir",
            str(log_dir),
        ],
        timeout=180,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Shared smoke training ({arm}, {total_timesteps}) failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    run_name = f"ppo_inmoov_{arm}"
    info = {
        "root": sub,
        "save_dir": save_dir,
        "log_dir": log_dir,
        "final_model": save_dir / f"{run_name}_final.zip",
        "vecnorm": save_dir / f"{run_name}_vecnormalize.pkl",
        "best_model": save_dir / f"{run_name}_best" / "best_model.zip",
        "eval_npz": log_dir / run_name / "evaluations.npz",
    }
    _SMOKE_CACHE[key] = info
    return info


def check_model_weights_finite(model_path: Path) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Load PPO zip, verify all policy tensors finite, and return (obs_shape, act_shape)."""
    import numpy as np
    from stable_baselines3 import PPO

    model = PPO.load(str(model_path), device="cpu")
    params = model.get_parameters()
    policy_params = params.get("policy", {})
    if not policy_params:
        raise AssertionError(f"No policy parameters found in {model_path}")
    for pname, tensor in policy_params.items():
        if hasattr(tensor, "detach"):
            np_arr = tensor.detach().cpu().numpy()
        else:
            np_arr = np.asarray(tensor)
        if np.issubdtype(np_arr.dtype, np.number) and not np.all(np.isfinite(np_arr)):
            raise AssertionError(
                f"Non-finite weights in {model_path} [policy.{pname}]"
            )
    return tuple(model.observation_space.shape), tuple(model.action_space.shape)


def get_process_max_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_maxrss / 1024.0


class E2ETestCase(unittest.TestCase):
    """Base TestCase providing isolated temp dirs and safe env cleanup."""

    def make_temp_dir(self, prefix: str = "inmoov_e2e_") -> Path:
        td = tempfile.TemporaryDirectory(prefix=prefix)
        self.addCleanup(td.cleanup)
        return Path(td.name)

    def create_env(self, **kwargs: Any):
        ensure_repo_on_syspath()
        from envs.inmoov_reach_env import InMoovReachEnv

        env = InMoovReachEnv(**kwargs)

        def _cleanup() -> None:
            try:
                env.close()
            finally:
                gc.collect()

        self.addCleanup(_cleanup)
        return env
