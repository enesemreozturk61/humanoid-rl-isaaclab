import math
import torch
from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from .velocity_env_cfg import VelocityEnvCfg, VelocityRewardsCfg, VelocityEnvCfg_PLAY
import limx_rl_forge.tasks.locomotion.mdp as mdp

@configclass
class JumpRewardsCfg(VelocityRewardsCfg):
    # Disable forward/lateral walking tracking rewards to keep robot strictly in place
    track_lin_vel_xy_exp = None
    track_ang_vel_z_exp = None
    gait = None
    feet_air_time = None
    feet_clearance = None

    # In-place explosive jumping rewards (Maximum Vertical Elevation)
    root_height_max = RewTerm(
        func=mdp.root_height_max,
        params={"nominal_height": 0.72, "asset_cfg": SceneEntityCfg("robot")},
        weight=15.0,
    )
    root_vertical_velocity = RewTerm(
        func=mdp.root_vertical_velocity_jump,
        params={"asset_cfg": SceneEntityCfg("robot")},
        weight=10.0,
    )
    # Heavy penalty for horizontal movement to guarantee jumping STRICTLY IN PLACE
    horizontal_drift = RewTerm(
        func=mdp.horizontal_drift_l2,
        params={"asset_cfg": SceneEntityCfg("robot")},
        weight=-4.0,
    )

@configclass
class JumpEnvCfg(VelocityEnvCfg):
    rewards: JumpRewardsCfg = JumpRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        # Set 2048 parallel envs for optimal memory
        self.scene.num_envs = 2048

        # Flat plane ground for ultra-fast GPU simulation (15,000+ FPS)
        if hasattr(self.scene, "terrain") and self.scene.terrain is not None:
            self.scene.terrain.terrain_type = "plane"
            self.scene.terrain.terrain_generator = None
        if hasattr(self, "curriculum") and hasattr(self.curriculum, "terrain_levels"):
            self.curriculum.terrain_levels = None

        # Lock velocity commands to (0, 0, 0) so it never walks
        if hasattr(self, "commands") and hasattr(self.commands, "base_velocity"):
            self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
            self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
            self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
            self.commands.base_velocity.ranges.heading = (0.0, 0.0)
            self.commands.base_velocity.rel_standing_envs = 1.0

        # Allow vertical jumping without early root termination
        self.terminations.root_height_below_minimum.params["minimum_height"] = 0.20
        self.terminations.base_contact = None  # Don't terminate on crouching
        
        # Sized PhysX buffers for RTX 4090
        self.sim.physx.gpu_max_rigid_contact_count = 2**22  # 4,194,304
        self.sim.physx.gpu_max_rigid_patch_count = 2**21    # 2,097,152
        self.sim.physx.gpu_found_lost_pairs_capacity = 2**21
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 2**21
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 2**21

                # Camera angle for high-visibility jump perspective with clear feet and legs
        if hasattr(self, "viewer") and self.viewer is not None:
            self.viewer.origin_type = "world"
            self.viewer.env_index = 0
            self.viewer.eye = (3.4, 2.4, 0.55)
            self.viewer.lookat = (0.0, 0.0, 0.45)

@configclass
class JumpEnvCfg_PLAY(JumpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        if hasattr(self.scene, "terrain") and self.scene.terrain is not None:
            self.scene.terrain.terrain_type = "plane"
            self.scene.terrain.terrain_generator = None
        if hasattr(self, "viewer") and self.viewer is not None:
            self.viewer.origin_type = "world"
            self.viewer.env_index = 0
            self.viewer.eye = (3.4, 2.4, 0.55)
            self.viewer.lookat = (0.0, 0.0, 0.45)
