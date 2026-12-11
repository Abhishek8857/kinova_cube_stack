# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_tasks.utils import PresetCfg

# from isaaclab.sensors import CameraCfg   # re-enable together with the camera entry below


_ASSET_DIR = "/workspace/kinova_cube_stack/src/kinova_cube_stack/assets/isaaclab_assets"


@configclass
class KinovaPhysicsCfg(PresetCfg):
    """Physics presets for the cube-stacking environment."""

    ovphysx: OvPhysxCfg = OvPhysxCfg()
    physx: OvPhysxCfg = ovphysx
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=100,
            nconmax=50,
            cone="pyramidal",
            impratio=1,
            integrator="implicitfast",
        ),
        num_substeps=1,
        debug_mode=False,
        use_cuda_graph=True,
    )
    default: NewtonCfg = newton_mjwarp

@configclass
class KinovaSceneCfg(InteractiveSceneCfg):
    """Scene: everything here is spawned and cloned per environment automatically."""

    # Robot
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{_ASSET_DIR}/kinova_isaaclab_changed.usd"),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.82),
            rot=(0.0, 0.0, 0.0, 1.0),  # identity quaternion in XYZW 
            joint_pos={
                "joint_1": 0.0,
                "joint_2": -0.7650,
                "joint_3": 3.14,
                "joint_4": -2.13,
                "joint_5": 0.0,
                "joint_6": -1.2,
                "joint_7": 1.55,
                "finger_joint": 0.0,
                "right_outer_knuckle_joint": 0.0,
                "left_outer_finger_joint": 0.0,
                "right_outer_finger_joint": 0.0,
                "left_inner_finger_joint": -0.0,
                "right_inner_finger_joint": 0.0,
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
                damping=40.0,
            ),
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
        },
    )

    # Table
    table: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/ThorTable",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{_ASSET_DIR}/thor_table.usd",
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.81)),
    )

    # Red cube
    red_cube: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/RedCube",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{_ASSET_DIR}/red_block.usd"),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.45, -0.1, 0.88)),
    )

    # Green cube
    green_cube: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/GreenCube",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{_ASSET_DIR}/green_block.usd"),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.45, 0.1, 0.88)),
    )

    # Ground + light (global, not per-env)
    ground: AssetBaseCfg = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0),
    )

    # Camera: not required at the moment. To re-enable, import CameraCfg above and uncomment.
    # camera: CameraCfg = CameraCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/kinova_robotiq/gen3n7_instanceable/end_effector_link/camera_mount/RSD455",
    #     update_period=0.1,
    #     height=480,
    #     width=640,
    #     data_types=["rgb", "distance_to_image_plane"],
    #     spawn=None,  # camera prim already exists in the USD
    #     offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), convention="world"),
    # )


@configclass
class KinovaCubeStackEnvCfg(DirectRLEnvCfg):
    # Environment
    decimation: int = 2
    episode_length_s: float = 20.0

    # Spaces
    action_space: int = 8  # joint space (7 arm + 1 finger)
    observation_space: int = 47
    state_space: int = 0

    # Simulation
    sim: SimulationCfg = SimulationCfg(dt=1 / 120, render_interval=decimation, physics=KinovaPhysicsCfg())

    # Scene
    scene: KinovaSceneCfg = KinovaSceneCfg(num_envs=16, env_spacing=3.0)