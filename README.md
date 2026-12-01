# InMoov-MuJoCo-RL — Free Open-Source CPU-Optimized Humanoid Arm Reinforcement Learning

[![License: AGPL v3](https://img.shields.io/badge/License-AGPLv3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![Physics: MuJoCo](https://img.shields.io/badge/Physics-MuJoCo-green.svg)](https://mujoco.org/)
[![RL: PPO / SB3](https://img.shields.io/badge/RL-PPO%20%7C%20SB3-purple.svg)](https://stable-baselines3.readthedocs.io/)

![InMoov-MuJoCo-RL Architecture](docs/architecture.png)

**InMoov-MuJoCo-RL** is a **free, open-source, CPU-optimized reinforcement learning workspace** for the **InMoov open-source 3D-printed humanoid robot**. Built with **MuJoCo**, **Gymnasium**, **Stable-Baselines3 (PPO)**, and **CPU-only PyTorch**, it compiles ROS2 XACRO robot descriptions directly into fast MuJoCo MJCF models (`models/inmoov_reach.xml`) and trains 5-DOF arm reaching policies across 8 parallel environments on a standard laptop CPU.

---

## Problem Statement & Societal Impact

### The Problem
1. **GPU & Proprietary Simulator Barriers:** Most humanoid RL benchmarks assume multi-GPU workstations or paid physics engines, shutting out students, makers, and open-hardware builders working with 3D-printed robots like InMoov.
2. **Slow URDF-to-RL Iteration:** Manually converting ROS2 XACRO meshes/joints into stable MuJoCo MJCF models with proper collision, actuator, and camera setups is error-prone.

### The Open-Source Solution
- **Automated XACRO → MJCF Compiler (`scripts/build_mjcf.py`):** Programmatically converts InMoov ROS2 descriptions into a clean, RL-ready `inmoov_reach.xml` MJCF model.
- **CPU-Tuned Parallel PPO (`scripts/train_ppo.py`):** Uses `SubprocVecEnv` (e.g., 8 parallel workers) and `uv`-managed CPU PyTorch to train 300k+ timesteps smoothly on an 8-thread / 16 GB RAM laptop.
- **Headless EGL Rendering & Video Eval (`scripts/eval_policy.py`):** Evaluates trained policies and exports MP4 rollouts (`25` FPS RGB arrays) without requiring a display server.

---

## Theoretical Foundations & Control Design

1. **5-DOF Kinematic Reaching MDP (`InMoovReachEnv`):**
   - **Arm Isolation:** Supports independent `left` or `right` 5-DOF arm training while keeping the inactive arm isolated.
   - **Dense Distance + Control Regularization Reward:** Penalizes end-effector-to-target Euclidean distance while regularizing joint velocities/torques for smooth, hardware-safe trajectories.
2. **Proximal Policy Optimization (PPO) with `SubprocVecEnv`:**
   Decouples MuJoCo physics stepping across CPU cores to maximize sample throughput per wall-clock second.

```mermaid
flowchart LR
    A[InMoov ROS2 XACRO] -->|build_mjcf.py| B[MuJoCo MJCF: models/inmoov_reach.xml]
    B --> C[Gymnasium Env: InMoovReachEnv]
    C -->|8x SubprocVecEnv| D[Stable-Baselines3 PPO CPU]
    D -->|Trained Policy| E[eval_policy.py -> MP4 + Metrics]
```

---

## Feature Map & Implemented Components

| Component | Capabilities | File |
| :--- | :--- | :--- |
| **MJCF Model & Builder** | Compiles InMoov XACRO into MuJoCo MJCF with reach targets & cameras | [`scripts/build_mjcf.py`](scripts/build_mjcf.py), [`models/inmoov_reach.xml`](models/inmoov_reach.xml) |
| **Gymnasium Reach Env** | Dual-arm isolation, dense reward, success threshold info, EGL RGB rendering | [`envs/inmoov_reach_env.py`](envs/inmoov_reach_env.py) |
| **CPU PPO Trainer** | Multi-env `SubprocVecEnv` PPO training with TensorBoard logging | [`scripts/train_ppo.py`](scripts/train_ppo.py) |
| **Policy Evaluator** | Multi-episode evaluation and MP4 video rendering | [`scripts/eval_policy.py`](scripts/eval_policy.py) |
| **Verification & E2E Suite** | Tier-1 feature checks, EGL headless render check, SubprocVecEnv smoke tests | [`tests/verify_r1.py`](tests/verify_r1.py), [`tests/e2e/`](tests/e2e/) |

---

## Quickstart

```bash
# 1. Clone the repository
git clone https://github.com/surajsurve4511/InMoov-MuJoCo-RL.git
cd InMoov-MuJoCo-RL

# 2. Set up Python 3.11 environment (via uv)
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install mujoco gymnasium stable-baselines3 torch --index-url https://download.pytorch.org/whl/cpu

# 3. Train 5-DOF right arm reaching across 8 CPU workers
python scripts/train_ppo.py --arm right --n-envs 8 --total-timesteps 300000

# 4. Evaluate & render video
python scripts/eval_policy.py --arm right --episodes 10 --video logs/eval_right.mp4
```

---

## Pending Work & Roadmap (Call for Contributors)
- [ ] **Bimanual Dual-Arm Coordination:** Simultaneous left+right arm manipulation tasks.
- [ ] **Grasping & Hand Actuation:** Add 5-finger InMoov tendon actuators to the MJCF model.
- [ ] **Sim-to-Real ROS2 Bridge:** Export trained PPO policies directly to [`InMoov-ROS2-LLM-Control`](https://github.com/surajsurve4511/InMoov-ROS2-LLM-Control).

See [CONTRIBUTING.md](CONTRIBUTING.md) to get started.

---

## Legal, Licensing & Attribution

- **Open-Source License:** **GNU AGPL-3.0-or-later** — see [LICENSE](LICENSE).
- **Research & Prior Art Citation:** See [CITATION.cff](CITATION.cff).
- **Commercial / Proprietary Licensing:** Contact **Suraj Prakash Surve** (`@surajsurve4511` / [surajsurve4511.github.io](https://surajsurve4511.github.io)).

---

**Topics & Tags:** `#inmoov` `#mujoco` `#reinforcement-learning` `#humanoid-robotics` `#ppo` `#stable-baselines3` `#gymnasium` `#cpu-rl` `#open-source-robotics`
