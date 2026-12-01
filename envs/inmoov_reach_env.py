"""Gymnasium environment for InMoov 5-DOF arm reaching in MuJoCo."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "inmoov_reach.xml"

ARM_CONFIGS = {
    "right": {
        "joints": [
            "r_shoulder_out_joint",
            "r_shoulder_lift_joint",
            "r_upper_arm_roll_joint",
            "r_elbow_flex_joint",
            "r_wrist_roll_joint",
        ],
        "site": "r_hand_site",
    },
    "left": {
        "joints": [
            "l_shoulder_out_joint",
            "l_shoulder_lift_joint",
            "l_upper_arm_roll_joint",
            "l_elbow_flex_joint",
            "l_wrist_roll_joint",
        ],
        "site": "l_hand_site",
    },
}


class InMoovReachEnv(gym.Env):
    """5-DOF InMoov arm 3D target-reaching environment optimized for CPU MuJoCo."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        arm: str = "right",
        max_episode_steps: int = 120,
        frame_skip: int = 8,
        action_scale: float = 0.08,
        success_threshold: float = 0.035,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if arm not in ARM_CONFIGS:
            raise ValueError(f"arm must be 'right' or 'left', got '{arm}'")

        self.model_path = Path(model_path)
        self.arm = arm
        self.max_episode_steps = max_episode_steps
        self.frame_skip = frame_skip
        self.action_scale = action_scale
        self.success_threshold = success_threshold
        self.render_mode = render_mode

        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)

        cfg = ARM_CONFIGS[arm]
        self.joint_names = cfg["joints"]
        self.qpos_ids = np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in self.joint_names])
        self.dof_ids = np.array([self.model.jnt_dofadr[self.model.joint(n).id] for n in self.joint_names])
        self.act_ids = np.array([self.model.actuator(f"act_{n}").id for n in self.joint_names])
        self.site_id = self.model.site(cfg["site"]).id
        self.target_mocap_id = self.model.body("target_marker").mocapid[0]
        preferred_cam = f"front_{self.arm}"
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, preferred_cam)
        self.camera_name = preferred_cam if cam_id >= 0 else "front_right"

        self.joint_low = self.model.jnt_range[[self.model.joint(n).id for n in self.joint_names], 0]
        self.joint_high = self.model.jnt_range[[self.model.joint(n).id for n in self.joint_names], 1]

        n_joints = len(self.joint_names)
        # Obs: [qpos (5), qvel (5), ee_pos (3), target_pos (3), ee_to_target (3)] = 19
        obs_dim = n_joints * 2 + 9
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(n_joints,), dtype=np.float32)

        self._ctrl_target = np.zeros(n_joints, dtype=np.float64)
        self._target_pos = np.zeros(3, dtype=np.float64)
        self._step_count = 0
        self._renderer: mujoco.Renderer | None = None

    def _sample_reachable_target(self) -> np.ndarray:
        """Sample a guaranteed-reachable 3D target via forward kinematics."""
        q_rand = self.np_random.uniform(
            low=self.joint_low + 0.1 * (self.joint_high - self.joint_low),
            high=self.joint_high - 0.1 * (self.joint_high - self.joint_low),
        )
        self.data.qpos[self.qpos_ids] = q_rand
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site_id].copy()

    def _get_obs(self) -> np.ndarray:
        qpos = self.data.qpos[self.qpos_ids]
        qvel = self.data.qvel[self.dof_ids]
        ee_pos = self.data.site_xpos[self.site_id]
        delta = self._target_pos - ee_pos
        return np.concatenate([qpos, qvel, ee_pos, self._target_pos, delta]).astype(np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        # Sample reachable target first, then reset arm near home with small jitter
        self._target_pos = self._sample_reachable_target()
        mujoco.mj_resetData(self.model, self.data)

        q_init = np.clip(
            self.np_random.uniform(-0.15, 0.15, size=len(self.joint_names)),
            self.joint_low,
            self.joint_high,
        )
        self.data.qpos[self.qpos_ids] = q_init
        if self.model.njnt > 0:
            limited_jnts = self.model.jnt_limited.astype(bool)
            jnt_qpos_ids = self.model.jnt_qposadr[limited_jnts]
            self.data.qpos[jnt_qpos_ids] = np.clip(
                self.data.qpos[jnt_qpos_ids],
                self.model.jnt_range[limited_jnts, 0],
                self.model.jnt_range[limited_jnts, 1],
            )
        self._ctrl_target = q_init.copy()
        self.data.ctrl[self.act_ids] = self._ctrl_target
        if self.model.nu > 0:
            limited = self.model.actuator_ctrllimited.astype(bool)
            self.data.ctrl[limited] = np.clip(
                self.data.ctrl[limited],
                self.model.actuator_ctrlrange[limited, 0],
                self.model.actuator_ctrlrange[limited, 1],
            )
        self.data.mocap_pos[self.target_mocap_id] = self._target_pos

        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        return self._get_obs(), {"distance": float(np.linalg.norm(self._target_pos - self.data.site_xpos[self.site_id]))}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(action, -1.0, 1.0)
        self._ctrl_target = np.clip(
            self._ctrl_target + action * self.action_scale,
            self.joint_low,
            self.joint_high,
        )
        self.data.ctrl[self.act_ids] = self._ctrl_target

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        ee_pos = self.data.site_xpos[self.site_id]
        dist = float(np.linalg.norm(self._target_pos - ee_pos))
        is_success = dist < self.success_threshold

        # Dense distance + precision shaping + smoothness penalty + success bonus
        reward = -dist + 0.5 * np.exp(-15.0 * dist) - 0.01 * float(np.sum(np.square(action)))
        if is_success:
            reward += 2.0

        terminated = False
        truncated = self._step_count >= self.max_episode_steps
        info = {"distance": dist, "is_success": is_success}
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        self._renderer.update_scene(self.data, camera=self.camera_name)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
