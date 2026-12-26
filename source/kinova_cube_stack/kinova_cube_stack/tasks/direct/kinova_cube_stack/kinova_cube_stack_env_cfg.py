# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.sensors import CameraCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass


_ASSET_DIR = "/root/isaaclab_assets/isaaclab_assets"

@configclass
class KinovaCubeStackEnvCfg(DirectRLEnvCfg):
    # Environment
    decimation: int = 2
    episode_length_s: float = 20.0
    
    # Spaces
    action_space: int = 8 # For joint space
    observation_space: int = 47
    state_space: int = 0

    # Arm control
    arm_action_scale: float = 0.02   # Max change of the joint target per step (rad)
    max_target_lead: float = 0.2     # Max distance between joint target and actual joint (rad)
    
    # Simulation
    sim: SimulationCfg = SimulationCfg(dt=1/120, render_interval=decimation)

    # Scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=16,
        env_spacing=3,
        replicate_physics=False     
    )
    
    # Robot
    robot_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{_ASSET_DIR}/kinova_isaaclab.usd"),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.82), 
            rot=(1.0, 0.0, 0.0, 0.0), 
            # Start pose: gripper above the table, pointing straight down
            joint_pos={
                "joint_1": 0.0,
                "joint_2": 0.287,
                "joint_3": 3.14,
                "joint_4": -1.749,
                "joint_5": 0.0,
                "joint_6": -1.105,
                "joint_7": 1.55,
                "finger_joint": 0.0,
                "right_outer_knuckle_joint":        0.0,
                "left_outer_finger_joint":          0.0,
                "right_outer_finger_joint":         0.0,
                "left_inner_finger_joint":         -0.0,
                "right_inner_finger_joint":         0.0,
                "left_inner_finger_knuckle_joint": -0.0,
                "right_inner_finger_knuckle_joint": -0.0,
            },
        ),
        actuators={
            "arm_joints": ImplicitActuatorCfg(
                joint_names_expr=["joint_[1-4]"],
                stiffness=400.0,
                damping=40.0,
            ),
            "arm_wrist": ImplicitActuatorCfg(
                joint_names_expr=["joint_[5-7]"],
                stiffness=400.0,
                damping=40.0,
            ),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=["finger_joint"],
                stiffness=400.0,
                damping=40.0
            ) ,
            "gripper_mimic": ImplicitActuatorCfg(   
                joint_names_expr=[
                    "right_outer_knuckle_joint",
                    "left_outer_finger_joint",
                    "right_outer_finger_joint",
                    "left_inner_finger_joint",
                    "right_inner_finger_joint",
                    "left_inner_finger_knuckle_joint",
                    "right_inner_finger_knuckle_joint",
                ],
                stiffness=200.0,
                damping=20.0,
            ),
        }
    )
    
    
    # Camera Config
    camera_cfg: CameraCfg = CameraCfg(
        prim_path="/World/envs/env_.*/Robot/kinova_robotiq/gen3n7_instanceable/end_effector_link/camera_mount/RSD455",
        update_period=0.1,
        height=480,
        width=640,
        data_types=["rgb", "distance_to_image_plane"],
        
        # Using the camera prim already from the USD
        spawn=None,
        
        # Offset kept as identity as the orientation is already in the USD
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"
        )
    )
    
    # Table
    table_cfg: sim_utils.UsdFileCfg = sim_utils.UsdFileCfg(
        usd_path=f"{_ASSET_DIR}/thor_table.usd",
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
    )
   
    # Red Cube 
    red_cube_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/RedCube",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{_ASSET_DIR}/red_block.usd"),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.45, -0.1, 0.88),
        ),
    )
    
    # Green Cube 
    green_cube_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/GreenCube",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{_ASSET_DIR}/green_block.usd"),
        init_state=RigidObjectCfg.InitialStateCfg(  
            pos=(0.45, 0.1, 0.88),
        ),
        
    )
    
    
    
    
    
    
    