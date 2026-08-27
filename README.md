# LimX Oli 31-DoF Humanoid: Locomotion & In-Place Jumping via IsaacLab (PPO)

Reinforcement learning implementation for bipedal locomotion (forward/lateral walking) and explosive in-place vertical jumping on the **LimX Oli (HU_D04)** 31-DoF humanoid robot using **NVIDIA Isaac Sim 4.0**, **IsaacLab**, and **RSL-RL (PPO)**.

---

## Demonstrations

### Simulation Demos

| Forward Walking (1.5 m/s) | In-Place Explosive Jumping |
| :---: | :---: |
| ![Walking Demo](videos/walking_demo.gif) | ![Jumping Demo](videos/jumping_demo.gif) |
| *Stable bipedal gait with arm swing synchronization* | *Crouching, vertical thrust (v_z > 1.4 m/s), and balanced landing* |

---

## Visual Sequence Analysis

### 1. Locomotion Gait Cycle
Simulation snapshots during forward walking showing foot clearance and body balance:

| Contact Phase | Single Support / Swing | Dual Support | Stride Transition |
| :---: | :---: | :---: | :---: |
| ![Gait 0](docs/images/walking_frame_0.jpg) | ![Gait 1](docs/images/walking_frame_1.jpg) | ![Gait 2](docs/images/walking_frame_2.jpg) | ![Gait 3](docs/images/walking_frame_3.jpg) |

### 2. Vertical Jump Progression
Sequence from standing balance to deep crouching, aerial takeoff, and landing recovery:

| Standing Posture | Pre-Jump Crouch | Peak Elevation / Air Clearance | Touchdown & Stabilization |
| :---: | :---: | :---: | :---: |
| ![Jump 0](docs/images/jump_frame_0.jpg) | ![Jump 1](docs/images/jump_frame_1.jpg) | ![Jump 2](docs/images/jump_frame_2.jpg) | ![Jump 3](docs/images/jump_frame_3.jpg) |

---

## System Details

### Robot Hardware Model
* **Model:** LimX Dynamics Oli Humanoid (`HU_D04`)
* **Total Actuated DoF:** 31
  * **Legs:** 2 x 6 = 12 DoF (Hip Yaw, Roll, Pitch, Knee Pitch, Ankle Pitch, Ankle Roll)
  * **Waist:** 3 DoF (Yaw, Roll, Pitch)
  * **Arms:** 2 x 7 = 14 DoF (Shoulder Pitch, Roll, Yaw, Elbow Pitch, Wrist Yaw, Roll, Pitch)
  * **Head / Neck:** 2 DoF

### Simulation Environment
* **Platform:** NVIDIA Isaac Sim 4.0 + IsaacLab
* **Physics Engine:** GPU PhysX 5 Tensor API
* **Simulation Step:** 200 Hz (dt = 0.005 s)
* **Policy Rate:** 50 Hz (Decimation = 4)
* **Parallel Environments:** 2048 envs on single NVIDIA RTX 4090 (~7,600 FPS throughput)

---

## Reward Formulation

### 1. Locomotion (Walking)
* **Velocity Tracking:** Exponential kernels on linear velocity (v_x, v_y) and yaw rate (omega_z).
* **Gait Shaping:** Periodic contact phase rewards, foot air-time incentives, and foot clearance height targets.
* **Energy & Regularization:** L2 penalties on joint torques, joint acceleration, action rate of change, and joint limit violations.

### 2. In-Place Jumping
* **Vertical Elevation (w=15.0):** Maximizes root height above nominal standing height (z_0 = 0.72 m).
* **Takeoff Velocity (w=10.0):** Rewards explosive positive vertical velocity max(0, v_z).
* **In-Place Constraint (w=-4.0):** Heavy L2 penalty on planar horizontal drift to keep the robot centered.
* **Orientation Penalty (w=-0.1):** Penalizes torso roll and pitch deviations.

---

## Directory Layout

```
├── checkpoints/
│   ├── humanoid_walking_model_5998.pt    # Pretrained walking policy (5,998 iterations)
│   └── humanoid_jumping_model_6200.pt    # Pretrained in-place jumping policy
├── docs/
│   └── images/                           # High-resolution simulation screenshots
├── videos/
│   ├── walking_demo.gif                  # Walking GIF demo
│   └── jumping_demo.gif                  # Jumping GIF demo
├── source/
│   └── limx_rl_forge/
│       └── tasks/locomotion/
│           ├── mdp/                      # Custom rewards, observations, and terminations
│           └── robots/oli/31dof/         # Environment & reward configurations
├── scripts/
│   └── rsl_rl/
│       ├── train.py                      # PPO training script
│       ├── play.py                       # Policy evaluation & rendering script
│       └── wrappers.py                   # Tensor observation/action wrappers
└── README.md
```

---

## Quickstart

### Environment Setup
1. Install [NVIDIA Isaac Sim 4.0](https://developer.nvidia.com/isaac-sim).
2. Install [IsaacLab](https://isaac-sim.github.io/IsaacLab/).
3. Clone this repository:
```bash
git clone https://github.com/enesemreozturk61/humanoid-rl-isaaclab.git
cd humanoid-rl-isaaclab
pip install -e source/limx_rl_forge
```

### Running Pretrained Policies

#### Play Walking Policy
```bash
python scripts/rsl_rl/play.py \
    --task LimX-Oli-31dof-Velocity-Play \
    --checkpoint checkpoints/humanoid_walking_model_5998.pt \
    --num_envs 1
```

#### Play Jumping Policy
```bash
python scripts/rsl_rl/play.py \
    --task LimX-Oli-31dof-Jump-Play \
    --checkpoint checkpoints/humanoid_jumping_model_6200.pt \
    --num_envs 1
```

### Training

```bash
# Train walking policy from scratch
python scripts/rsl_rl/train.py --task LimX-Oli-31dof-Velocity --headless

# Fine-tune jumping policy from walking checkpoint
python scripts/rsl_rl/train.py \
    --task LimX-Oli-31dof-Jump \
    --resume \
    --checkpoint checkpoints/humanoid_walking_model_5998.pt \
    --headless
```

---

## License
MIT License
