# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.sensors import Camera
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import sample_uniform

from .kinova_cube_stack_env_cfg import KinovaCubeStackEnvCfg


class KinovaCubeStackEnv(DirectRLEnv):
    cfg: KinovaCubeStackEnvCfg

    def __init__(self, cfg: KinovaCubeStackEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        self.red_cube = RigidObject(self.cfg.red_cube_cfg)
        self.green_cube = RigidObject(self.cfg.green_cube_cfg)
        
        # Camera config: Not required at the moment
        # self.camera = Camera(self.cfg.camera_cfg)
        
        spawn_ground_plane("/World/ground", GroundPlaneCfg())
        self.scene.clone_environments(copy_from_source=False)
        self.cfg.table_cfg.func(
            "/World/envs/env_.*/ThorTable",
            self.cfg.table_cfg,
            translation=(0.0, 0.0, 0.81),
        )
        
        # Scene Articulations
        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["red_cube"] = self.red_cube
        self.scene.rigid_objects["green_cube"] = self.green_cube
        
        # Camera Config: Not required at the moment
        # self.scene.sensors["camera"] = self.camera

        # Light
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0)
        light_cfg.func("/World/Light", light_cfg)

        # Find the end effector position
        self.eef_id = self.robot.find_bodies("end_effector_link")[0][0]
        
        # Find the Finger position
        self.finger_id = self.robot.find_joints("finger_joint")[0][0]
        
        print(f"[INFO] End Effector Index: {self.eef_id}")
        print(f"[INFO] Finger Joint Index: {self.finger_id}")
        

    
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        pass
    
    def _apply_action(self) -> None:
        pass
    
    def _get_observations(self) -> dict:
    
        # Get the Camera observations from (N, H, W, 4) i.e RGBA channels to  in (N, H, W, 3) i.e RGB Channel
        # where N = Number of Environments, H = height, W = Width, and :3 removes the Alpha channel
        # rgb = self.camera.data.output["rgb"][..., :3]
        # depth = self.camera.data.output["distance_to_image_plane"]
        
        # ---- Get position of the Red cube -----
        # root_pose_w gives the position in WORLD coordinates. 
        # We subtract the env_origins to get the position RELATIVE to this environments origin
        red_cube_pos = self.red_cube.data.root_pos_w - self.scene.env_origins              # shape : (N, 3)
        red_cube_rot = self.red_cube.data.root_quat_w                                      # shape : (N, 4)
        
        # ---- Get position of the green cube ----
        green_cube_pos = self.green_cube.data.root_pos_w - self.scene.env_origins          # shape : (N, 3)
        green_cube_rot = self.green_cube.data.root_quat_w                                  # shape : (N, 4)
        
        # ---- Get position of the end effector ----
        # body_pose_w gives us positions of all links, we only need from the end effector
        # we do the same with body_quat_w
        eef_pos = self.robot.data.body_pose_w[:, self.eef_id, :] - self.scene.env_origins  # shape : (N, 3)
        eef_rot = self.robot.data.body_quat_w[:, self.eef_id, :]                           # shape : (N, 4)
        
        # ---- Get the Gripper State -----
        # joint_pos gives us all joint angles, we only need for the gripper
        # We have to use unsqueeze because we need to convert shape (N,) to (N, -1)
        finger = self.robot.data.joint_pos[:, self.finger_id, :].unsqueeze(-1)              # shape : (N, 1)
        
        # ---- Get Relative position of the red cube to end effector ----
        # This will allow us to determine where the red cube is w.r.t the end effector 
        # Directly relevant for polica training
        red_cube_to_eef = red_cube_pos - eef_pos
        
        # ---- Now we stack everything into one flat vector per environment ----
        # Final shape (N, 25)
        torch.cat([
            red_cube_pos,       # Red Cube Position
            red_cube_rot,       # Red Cube Rotation
            green_cube_pos,     # Green Cube Position
            green_cube_rot,     # Green Cube Rotation
            eef_pos,            # End Effector Position
            eef_rot,            # End Effector Rotation
            finger,             # Finger Position: is the gripper open
            red_cube_to_eef     # Distance from the red cube to the gripper       
        ])

    

    def _get_rewards(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        super()._reset_idx(env_ids)
        
        
        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = self.robot.data.default_joint_vel[env_ids]
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

        self.robot.set_joint_position_target(joint_pos, env_ids=env_ids)

        root_state = self.robot.data.default_root_state[env_ids].clone()        
        root_state[:, :3] += self.scene.env_origins[env_ids]
        self.robot.write_root_pose_to_sim(root_state[:, :7], env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids=env_ids)

        
        def _reset_rigid_with_noise(obj, env_ids):
            state = obj.data.default_root_state[env_ids].clone()
            state[:, :3] += self.scene.env_origins[env_ids]
            
            # Providing random offset to the cube positions
            state[:, :2] += sample_uniform(-0.1, 0.15, (len(env_ids), 2), device=self.device)
            
            obj.write_root_pose_to_sim(state[:, :7], env_ids=env_ids)
            obj.write_root_velocity_to_sim(state[:, 7:], env_ids=env_ids)

        _reset_rigid_with_noise(self.red_cube, env_ids)
        _reset_rigid_with_noise(self.green_cube, env_ids)


