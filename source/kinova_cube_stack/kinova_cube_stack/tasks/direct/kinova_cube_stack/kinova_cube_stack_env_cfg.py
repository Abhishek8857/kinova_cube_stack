# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass


_ASSET_DIR = "/root/workspaces/isaac-sim-lab/overlay_ws/src/robot_usd_files/isaaclab_assets/"

@configclass
class KinovaCubeStackEnvCfg(DirectRLEnvCfg):
    # Environment
    decimation: int = 2
    episode_length_s: float = 5.0
    
    # Spaces
    action_space: int = 1
    observation_space: int = 1
    state_space: int = 0
    
    # Simulation
    sim: SimulationCfg = SimulationCfg(dt=1/120, render_interval=decimation)

    # Scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=16,
        env_spacing=3,
        replicate_physics=True
    )
    
    # Robot
    robot_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{_ASSET_DIR}/kinova_isaaclab.usd"),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.82), 
            rot=(1.0, 0.0, 0.0, 0.0), 
            joint_pos={
                "joint_1": 0.0,
                "joint_2": 0.26,
                "joint_3": 3.14,
                "joint_4": -2.27,
                "joint_5": 0.0,
                "joint_6": 0.96,
                "joint_7": 1.57,
            },
        ),
        actuators={
            "arm_joints": ImplicitActuatorCfg(
                joint_names_expr=["joint_[1-7]"],
                stiffness=80.0,
                damping=4.0,
            )
        }
    )
    
    # Table
    table_cfg = sim_utils.UsdFileCfg(
        usd_path=f"{_ASSET_DIR}/thor_table.usd",
    )
   
    # Red Cube 
    red_cube_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/RedCube",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{_ASSET_DIR}/red_block.usd"),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.45, -0.08, 0.88),
        ),
    )
    
    # Green Cube 
    green_cube_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/GreenCube",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{_ASSET_DIR}/green_block.usd"),
        init_state=RigidObjectCfg.InitialStateCfg(  
            pos=(0.45, 0.08, 0.88),
        ),
        
    )
    
    
    
    
    
    
    