# 🤖 Humanoid RL: 31-DoF Bipedal Locomotion & In-Place Jumping

[![Isaac Sim](https://img.shields.io/badge/NVIDIA-Isaac%20Sim%204.0-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/isaac-sim)
[![IsaacLab](https://img.shields.io/badge/Framework-IsaacLab-blue)](https://isaac-sim.github.io/IsaacLab/)
[![RSL-RL](https://img.shields.io/badge/RL-RSL--RL%20(PPO)-orange)](https://github.com/leggedrobotics/rsl_rl)
[![Robot](https://img.shields.io/badge/Robot-LimX%20Oli%20(31--DoF)-darkgreen)](https://www.limxdynamics.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end deep reinforcement learning project for training dynamic **bipedal walking** and **explosive in-place vertical jumping** behaviors on the **31-Degree-of-Freedom LimX Oli Humanoid Robot** using **NVIDIA Isaac Sim 4.0**, **IsaacLab**, and **RSL-RL (PPO)**.

---

## 📽️ Demos

| 🚶 Dynamic Walking Locomotion | 🦿 In-Place Explosive Jumping |
| :---: | :---: |
| ![Humanoid Walking Demo](videos/walking_demo.gif) | ![Humanoid Jumping Demo](videos/jumping_demo.gif) |
| *Stable forward stride at 1.5 m/s with natural arm swing and gait synchronization.* | *Dynamic crouching, explosive vertical elevation ($v_z > 1.4\text{ m/s}$), and balanced landing.* |

---

## 🌟 Key Highlights & Achievements

- **31-DoF Full-Body Articulation**: Full control over 31 actuated degrees of freedom (legs, waist, arms, and wrists).
- **Fast GPU Simulation**: Achieved **7,500+ FPS** simulation throughput using GPU-accelerated PhysX tensors across 2048 parallel environments on an NVIDIA RTX 4090.
- **Custom MDP Reward Engineering**:
  - **Walking**: Gait phase matching, foot clearance, torso velocity tracking, and joint torque smoothness penalties.
  - **In-Place Jumping**: High-weight vertical elevation (`root_height_max: 15.0`), takeoff velocity (`root_vertical_velocity: 10.0`), and zero horizontal drift penalties (`horizontal_drift: -4.0`).
- **Sim-to-Real Ready Domain Randomization**: Joint friction, payload mass perturbations, actuator damping, and observation noise.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Environment: IsaacLab / Isaac Sim 4.0] -->|Observations: Joint Pos, Vel, Base IMU, Target Cmds| B[Actor-Critic Network: MLP 512-256-128]
    B -->|Actions: 31-DoF Joint Position Targets| C[PD Actuator Controller]
    C -->|Torques| A
    D[RSL-RL PPO Algorithm] -->|PPO Generalized Advantage Estimation & Policy Update| B
    E[Reward Manager] -->|Vertical Height, Air-Time, Gait, Drift Penalty| D
```

---

## 📁 Repository Structure

```
├── checkpoints/                        # Trained PyTorch policy weights
│   ├── humanoid_walking_model_5998.pt  # 5,998 iterations walking model
│   └── humanoid_jumping_model_6200.pt  # In-place explosive jumping model
├── videos/                             # Video and GIF demonstrations
│   ├── walking_demo.gif
│   ├── walking_demo.mp4
│   ├── jumping_demo.gif
│   └── jumping_demo.mp4
├── source/
│   └── limx_rl_forge/
│       └── tasks/locomotion/
│           ├── mdp/                    # Custom MDP rewards, observations & terminations
│           │   ├── rewards.py
│           │   ├── observations.py
│           │   └── terminations.py
│           └── robots/oli/31dof/       # Robot-specific environment definitions
│               ├── velocity_env_cfg.py # Walking environment & reward config
│               └── jump_env_cfg.py     # In-place jumping environment config
├── scripts/
│   └── rsl_rl/
│       ├── train.py                    # RSL-RL training entry point
│       ├── play.py                     # Visual playback and headless video rendering
│       └── wrappers.py                 # IsaacLab-to-RSL-RL tensor wrappers
└── README.md
```

---

## 🚀 Quickstart & Inference

### 1. Requirements
- Ubuntu 22.04 LTS
- NVIDIA Driver >= 535 with CUDA 12.x
- [NVIDIA Isaac Sim 4.0.0](https://developer.nvidia.com/isaac-sim)
- [IsaacLab](https://isaac-sim.github.io/IsaacLab/)

### 2. Running Pretrained Policies

#### 🚶 Play Walking Policy
```bash
./isaac-sim/python.sh scripts/rsl_rl/play.py \
    --task LimX-Oli-31dof-Velocity-Play \
    --checkpoint checkpoints/humanoid_walking_model_5998.pt \
    --num_envs 1
```

#### 🦿 Play Jumping Policy
```bash
./isaac-sim/python.sh scripts/rsl_rl/play.py \
    --task LimX-Oli-31dof-Jump-Play \
    --checkpoint checkpoints/humanoid_jumping_model_6200.pt \
    --num_envs 1
```

### 3. Training from Scratch

#### Train Walking Policy
```bash
./isaac-sim/python.sh scripts/rsl_rl/train.py \
    --task LimX-Oli-31dof-Velocity \
    --headless
```

#### Train Jumping Policy (Fine-Tuning from Walking Base)
```bash
./isaac-sim/python.sh scripts/rsl_rl/train.py \
    --task LimX-Oli-31dof-Jump \
    --resume \
    --load_run <run_timestamp> \
    --checkpoint model_5998.pt \
    --headless
```

---

## 🔬 Reward Formulation (In-Place Jump)

- **Height Maximization ($w_h = 15.0$)**: Rewards root position elevation above nominal standing height ($z_0 = 0.72\text{m}$).
- **Upward Velocity ($w_v = 10.0$)**: Rewards positive vertical velocity $\max(0, v_z)$.
- **Strict In-Place Constraint ($w_d = 4.0$)**: Heavy L2 penalty on planar velocity drift $\|v_{xy}\|^2$.
- **Action Smoothness & Joint Limit Penalties**: Ensures physically feasible actuator torques and avoids joint limit collisions.

---

## 📜 License
This project is licensed under the MIT License.
