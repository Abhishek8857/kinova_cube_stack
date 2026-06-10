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
        
        # Find the end effector position
        self.eef_id = self.robot.find_bodies("end_effector_link")[0][0]
        
        # Find the Finger position
        self.finger_id = self.robot.find_joints("finger_joint")[0][0]
        
        self._arm_joint_ids, _ = self.robot.find_joints(
            ["joint_1", "joint_2", "joint_3", "joint_4", 
            "joint_5", "joint_6", "joint_7", "finger_joint"])
        
        
        # ----------- DEBUG ----------------
        # joints = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "joint_7", "finger_joint"]
        # print(f"[INFO] Joints = {self.robot.find_joints('finger_joint')}")
        # print(f"[INFO] End Effector Index: {self.eef_id}")
        # print(f"[INFO] Finger Joint Index: {self.finger_id}")
        # print(f"[INFO] Controlled Joint indices: {self._arm_joint_ids}")
        # print(f"[INFO] Joint Positions: {self.robot.data.joint_pos}")
        # print(f"[INFO] Soft joint Position Limits: {self.robot.data.soft_joint_pos_limits}")
        # print(f"[INFO] Cube Data : {self.red_cube.data.root_pos_w}")
        # print(f"[INFO] Env Data : {self.scene.env_origins}")
                
        self._actions = torch.zeros(self.num_envs, 8, device=self.device)
        self._delta_joint_pos = torch.zeros(self.num_envs, 8, device=self.device)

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
    
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        # Actions come raw from the policy hence we need to scale them down
        # This is important so that the robot can do small, controlled movements 
        # Without this the robot would violently snap and move to extreme positions
        
        self.actions = actions.clone().clamp(-1.0, 1.0)
        self.delta_joint_pos = self.actions * 0.05
            
    def _apply_action(self) -> None:
        # Get the current joint positions first
        current_joint_positions = self.robot.data.joint_pos[:, self._arm_joint_ids]
        
        # Add Small delta to get the new target positions
        target_joint_positions = current_joint_positions + self.delta_joint_pos
        
        # Clamp the joint limits so that the robot can never reach impossible positions
        limits = self.robot.data.soft_joint_pos_limits[:, self._arm_joint_ids, :]
        target_joint_positions = target_joint_positions.clamp(
            limits[..., 0],                                                                     # Lower Bound 
            limits[..., 1]                                                                      # Upper Bound
            )
        
        # Send them to the robot PD Controller
        self.robot.set_joint_position_target(target_joint_positions, joint_ids=self._arm_joint_ids)
        
        
    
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
        eef_pos = self.robot.data.body_pos_w[:, self.eef_id, :] - self.scene.env_origins  # shape : (N, 3)
        eef_rot = self.robot.data.body_quat_w[:, self.eef_id, :]                           # shape : (N, 4)
        
        # ---- Get the Gripper State -----
        # joint_pos gives us all joint angles, we only need for the gripper
        # We have to use unsqueeze because we need to convert shape (N,) to (N, -1)
        finger = self.robot.data.joint_pos[:, self.finger_id].unsqueeze(-1)              # shape : (N, 1)
        
        # ---- Get Relative position of the red cube to end effector ----
        # This will allow us to determine where the red cube is w.r.t the end effector 
        # Directly relevant for polica training
        red_cube_to_eef = red_cube_pos - eef_pos
        
         # ------ DEBUG ---------
        # if self.num_envs > 0:
        #     print(f"[DEBUG] red_cube_pos env0: {red_cube_pos[0].cpu().numpy()}")
        #     print(f"[DEBUG] eef_pos env0: {eef_pos[0].cpu().numpy()}")
        #     print(f"[DEBUG] finger env0:  {finger[0].cpu().numpy()}")
            
        # ---- Now we stack everything into one flat vector per environment ----
        # Final shape (N, 25)
        obs = torch.cat([
            red_cube_pos,       # Red Cube Position
            red_cube_rot,       # Red Cube Rotation
            green_cube_pos,     # Green Cube Position
            green_cube_rot,     # Green Cube Rotation
            eef_pos,            # End Effector Position
            eef_rot,            # End Effector Rotation
            finger,             # Finger Position: is the gripper open
            red_cube_to_eef     # Distance from the red cube to the gripper       
        ], dim=-1)

        return {"policy": obs}
    

    def _get_rewards(self) -> torch.Tensor:
        
        # First collect the data required
        eef_pos = self.robot.data.body_pos_w[:, self.eef_id, :] - self.scene.env_origins
        red_pos = self.red_cube.data.root_pos_w - self.scene.env_origins
        green_pos = self.green_cube.data.root_pos_w - self.scene.env_origins
        finger = self.robot.data.joint_pos[:, self.finger_id]
        
        # ------- Stage 1: Reaching the Cube --------------
        # How far is the cube from the arm
        # We employ tanh to compress the distance between 0.0 and 1.0
        # This will allow us to calculate the reward accordingly:  low if far, high if close
        
        # Calculate the Euclidian distance between the two 3D Points
        dist_eef_from_red_cube = torch.norm(eef_pos - red_pos) 
        reach_reward = 1.0 - torch.tanh(dist_eef_from_red_cube/0.1)
        
        # -------- Stage 2: Grasping ----------------------
        # Reward is given only if both conditions are true
        # 1: The Gripper is close enough to the cube
        # 2: The Gripper is closing 
        is_near_red_cube = dist_eef_from_red_cube < 0.08                                # Is it within 8 cm
        is_gripper_closed = finger > 0.3                                                # Is it grasping
        grasp_reward = (is_near_red_cube and is_gripper_closed).float() * 2.0
        
        # -------- Stage 3: Lifting ----------------------
        # The Red cube spawns at z=0.88, so we give reward to the robot for lifting it
        red_cube_spawn_z = 0.88
        lift_height = ((red_pos[:, 2]) - red_cube_spawn_z).clamp(min=0.0)               # Cannot go negative
        lift_reward = lift_height * 10.0
        
        # -------- Stage 4: Placing ---------------------
        # Reward given only of the red cube has been lifted ( z > table + 5cm)
        # Reward added for moving the red cube (XY) to the green cubes (XY) position
        is_lifted = red_pos[:, 2] > (red_cube_spawn_z + 0.05)
        dist_to_green = torch.norm(red_pos[:, :2] - green_pos[:, :2], dim=-1)
        placing_reward = is_lifted.float() * (1.0 - torch.tanh(dist_to_green/0.1)) * 3.0
        
        # -------- Stage 5: Success ---------------------
        # Calculate the full 3D Distance between the cubes 
        # If the red cube is sitting on the green cube, distance should be ~cube height
        dist_red_to_green_cube = torch.norm(red_pos - green_pos, dim=-1)
        success = dist_red_to_green_cube < 0.06                                        # Stacked
        success_reward = success.float() * 10.0
        
        # Additional Rewards
        # 1. Introduce a time penalty, a small penalty to incentivise the robot to be fast
        # Without this the robot might stand still and keep on collecting reaching reward forever
        time_penalty = -0.01
        
        # Return all the rewards
        total_rewards = (
            reach_reward + 
            grasp_reward + 
            lift_reward + 
            placing_reward + 
            success_reward + 
            time_penalty
            )
        
        # print(f"[INFO] Reward Collected: f{total_rewards}")
        return total_rewards
                
          
    
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Time out
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        # Terminate if any joint goes out of safe range
        joint_pos = self.robot.data.joint_pos[:, self._arm_joint_ids]
        limits = self.robot.data.soft_joint_pos_limits[:, self._arm_joint_ids, :]

        joint_out_of_range = (
            (joint_pos < limits[..., 0]) | (joint_pos > limits[..., 1])
        ).any(dim=-1)

        # Terminate if either cube falls off the table
        red_cube_fell = self.red_cube.data.root_pos_w[:, 2] < 0.5
        green_cube_fell = self.green_cube.data.root_pose_w[:, 2] < 0.5
        
        # Terminate on success
        red_pos = self.red_cube.data.root_pos_w - self.scene.env_origins
        green_pos = self.green_cube.data.root_pos_w - self.scene.env_origins
        success   = torch.norm(red_pos - green_pos, dim=-1) < 0.06

        terminated = joint_out_of_range | red_cube_fell | green_cube_fell | success
        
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


