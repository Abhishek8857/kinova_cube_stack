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
from isaaclab.utils.math import matrix_from_quat, quat_apply, sample_uniform

from .kinova_cube_stack_env_cfg import KinovaCubeStackEnvCfg


class KinovaCubeStackEnv(DirectRLEnv):
    cfg: KinovaCubeStackEnvCfg

    def __init__(self, cfg: KinovaCubeStackEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        
        # Find the end effector position
        self.eef_id = self.robot.find_bodies("end_effector_link")[0][0]
        
        # Find the Finger position
        self.finger_id = self.robot.find_joints("finger_joint")[0][0]
        
        # Default spawn for cubes
        self.cube_spawn_z = self.red_cube.data.default_root_state[0, 2]        

        self._arm_joint_ids, _ = self.robot.find_joints(
            ["joint_1", "joint_2", "joint_3", "joint_4", 
            "joint_5", "joint_6", "joint_7", "finger_joint"])
        
        self._mimic_joint_ids = [8, 9, 10, 11, 12, 13, 14]
        self._mimic_ratios = torch.tensor(
            [1.0, 0.0, 0.0, -1.0, 1.0, -1.0, -1.0],
            device=self.device
        )
        self._actions = torch.zeros(self.num_envs, 8, device=self.device)
        self.arm_target = self.robot.data.default_joint_pos[:, self.arm_joint_ids].clone()
        self.finger_target = self.robot.data.default_joint_pos[:, self.finger_id].clone()
        self.gripper_close = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.gripper_wait = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.cube_lost = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        

        # Placed states reached by the policy itself, used as start states to learn the release
        # Each row: joint positions, arm target, red cube pose, green cube pose (poses relative to the env)
        self.placed_start = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.placed_buffer = torch.zeros(self.cfg.placed_buffer_size, self.robot.num_joints + 7 + 14, device=self.device)
        self.placed_count = 0

        # How long each cube has been stacked and released, and the result of the last 1000 normal attempts
        self.stacked_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.move_up_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.attempt_results = torch.zeros(1000, device=self.device)
        self.attempt_count = 0

        # Smoothed share of normally started robots with the cube in place, held or released
        self.lined_up_rate = 0.0
        # Smoothed gripper signal (before clamping) while the cube is in place and held
        self.gripper_signal = 0.0
        self.raw_gripper_action = torch.zeros(self.num_envs, device=self.device)
        
        
        # We Need to add offset to the tool as we cant select the end_effector_link as measuring point
        self.tcp_offset = torch.tensor([0.0, 0.0, 0.15], device=self.device)
        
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
        # print(f"[INFO] Robot Body Pos : {self.robot.data.body_pos_w}")
        # print(f"[INFO] Robot Quat : {self.robot.data.body_quat_w}")
        # print(f"[INFO] All joint positions: {self.robot.data.joint_pos}")
        # print(f"[INFO] All joint names: {self.robot.data.joint_names}")
        
                
    def get_tcp_pos(self):
        # Get the Flange position in World Frame
        flange_pos = self.robot.data.body_pos_w[:, self.eef_id, :]
        
        # Get the Flange orientation in World Frame
        flange_orient = self.robot.data.body_quat_w[:, self.eef_id, :]
        
        # Define the offset in local gripper frame 
        # We need to expand it to match the batch size (N, 3)  
        local_offset = self.tcp_offset.unsqueeze(0).expand(self.num_envs, -1)
            
        # Rotate the local offset into the World Frame
        world_offset = quat_apply(flange_orient, local_offset)
        
        # Add the rotated offset to the flange position
        tcp_world_pos = flange_pos + world_offset
        
        return tcp_world_pos

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        self.red_cube = RigidObject(self.cfg.red_cube_cfg)
        self.green_cube = RigidObject(self.cfg.green_cube_cfg)
        self.arm_joint_ids = list(range(7))        
        self.finger_joint_id = [7]                  
        self.controlled_joint_ids = list(range(8)) 
        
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
        
        self.raw_gripper_action = actions[:, 7].clone()
        self.actions = actions.clone().clamp(-1.0, 1.0)
        if self.cfg.fixed_move_up:
            self._apply_fixed_move_up()

        # positive action closes the gripper gently (0.43), otherwise it opens
        # After a switch the gripper keeps its command for a moment, like a real gripper. Otherwise a random "open"
        # lasts a single step, which only makes the cube slip and never shows that letting go pays off
        want_close = self.actions[:, 7] > 0
        self.gripper_wait = (self.gripper_wait - 1).clamp(min=0)
        switch = (want_close != self.gripper_close) & (self.gripper_wait == 0)
        self.gripper_close = torch.where(switch, want_close, self.gripper_close)
        self.gripper_wait = torch.where(switch, self.cfg.gripper_min_hold_steps, self.gripper_wait)
        self.finger_target = torch.where(self.gripper_close, self.cfg.gripper_closed_pos, 0.0)

        # Move the stored target instead of the measured position, so the arm holds its pose
        # when the action is zero instead of slowly sagging under gravity
        arm_pos = self.robot.data.joint_pos[:, self.arm_joint_ids]
        limits = self.robot.data.soft_joint_pos_limits[:, self.arm_joint_ids, :]
        target = self.arm_target + self.actions[:, :7] * self.cfg.arm_action_scale

        # Do not let the target run far ahead of the arm, e.g. when it pushes against the table
        target = target.clamp(arm_pos - self.cfg.max_target_lead, arm_pos + self.cfg.max_target_lead)
        self.arm_target = target.clamp(limits[..., 0], limits[..., 1])

    def _apply_fixed_move_up(self):
        # Starts once the policy has let go of a stacked cube, then replaces the policy until the episode ends
        start = self.stacked_steps >= self.cfg.move_up_delay_steps
        self.move_up_steps = torch.where(start | (self.move_up_steps > 0), self.move_up_steps + 1, 0)
        active = self.move_up_steps > 0
        if not active.any():
            return

        # Go up until the gripper is high enough, then hold still
        height = self.get_tcp_pos()[:, 2] - self.red_cube.data.root_pos_w[:, 2]
        go_up = (height < self.cfg.move_up_height) & (self.move_up_steps < self.cfg.move_up_max_steps)
        motion = torch.zeros(self.num_envs, 6, 1, device=self.device)
        motion[:, 2, 0] = go_up.float() * self.cfg.move_up_speed

        # Joint changes that move the gripper straight up without tilting it (damped least squares)
        # The robot base is fixed, so the Jacobian has no entry for the base link
        jacobian = self.robot.root_physx_view.get_jacobians()[:, self.eef_id - 1, :, self.arm_joint_ids]
        jacobian_t = jacobian.transpose(1, 2)
        damping = 1e-3 * torch.eye(6, device=self.device)
        joint_delta = (jacobian_t @ torch.linalg.solve(jacobian @ jacobian_t + damping, motion)).squeeze(-1)

        self.actions[active, :7] = (joint_delta / self.cfg.arm_action_scale).clamp(-1.0, 1.0)[active]
        self.actions[active, 7] = -1.0  # Keep the gripper open

    def _apply_action(self) -> None:
        target_joint_pos = torch.cat([self.arm_target, self.finger_target.unsqueeze(-1)], dim=-1)  # (N, 8)

        self.robot.set_joint_position_target(
            target_joint_pos,
            joint_ids=self.controlled_joint_ids
        )      
        
        finger_target = target_joint_pos[:, 7:8]             # (N, 1)
        mimic_targets = finger_target * self._mimic_ratios.unsqueeze(0)  # (N, 7)
        self.robot.set_joint_position_target(
            mimic_targets,
            joint_ids=self._mimic_joint_ids
        )  

        
    def _get_observations(self) -> dict:        
        # Get the Camera observations from (N, H, W, 4) i.e RGBA channels to  in (N, H, W, 3) i.e RGB Channel
        # where N = Number of Environments, H = height, W = Width, and :3 removes the Alpha channel
        # rgb = self.camera.data.output["rgb"][..., :3]
        # depth = self.camera.data.output["distance_to_image_plane"]
        
        # ---- Get position of the end effector ----
        # body_pose_w gives us positions of all links, we only need from the end effector
        # we do the same with body_quat_w
        eef_pos = self.get_tcp_pos() - self.scene.env_origins  # shape : (N, 3)
        eef_rot = self.robot.data.body_quat_w[:, self.eef_id, :]                           # shape : (N, 4)
        
        # ---- Get position of the Red cube -----
        # root_pose_w gives the position in WORLD coordinates. 
        # We subtract the env_origins to get the position RELATIVE to this environments origin
        red_cube_pos = self.red_cube.data.root_pos_w - self.scene.env_origins              # shape : (N, 3)
        red_cube_rot = self.red_cube.data.root_quat_w                                      # shape : (N, 4)

        # ---- Get position of the green cube ----
        green_cube_pos = self.green_cube.data.root_pos_w - self.scene.env_origins          # shape : (N, 3)
        green_cube_rot = self.green_cube.data.root_quat_w                                  # shape : (N, 4)
        
        # ----- Get Position of the red cube to green cube ----
        red_to_green_cube = red_cube_pos - green_cube_pos                                  # shape : (N, 3)
        
        # ----- Get Position of the green cube to end effector -----
        green_cube_to_eef = green_cube_pos - eef_pos                                       # shape : (N, 3)
        
        # ---- Get Relative position of the red cube to end effector ----
        # This will allow us to determine where the red cube is w.r.t the end effector 
        # Directly relevant for polica training
        red_cube_to_eef = red_cube_pos - eef_pos                                           # shape : (N, 3) 
        
        # ---- Get the Gripper State -----
        # joint_pos gives us all joint angles, we only need for the gripper
        # We have to use unsqueeze because we need to convert shape (N,) to (N, -1)
        finger = self.robot.data.joint_pos[:, self.finger_id].unsqueeze(-1)               # shape : (N, 1)
        
        # ---- Get the Joint positions ----
        # Required for the policy to know where the robot actually is
        joint_pos = self.robot.data.joint_pos[:, self._arm_joint_ids]                     # shape : (N, 8)
        
        # ------ DEBUG ---------
        # if self.num_envs > 0:
        #     print(f"[DEBUG] red_cube_pos env0: {red_cube_pos[0].cpu().numpy()}")
        #     print(f"[DEBUG] eef_pos env0: {eef_pos[0].cpu().numpy()}")
        #     print(f"[DEBUG] finger env0:  {finger[0].cpu().numpy()}")
            
        # ------ Get Joint Velocities to see how fast the robot is moving -----
        joint_vel = self.robot.data.joint_vel[:, self._arm_joint_ids]                     # Shape: (N, 8)
        
        # ---- Now we stack everything into one flat vector per environment ----
        # Final shape (N, 48)
        obs = torch.cat([
            red_cube_pos,       # Red Cube Position
            red_cube_rot,       # Red Cube Rotation
            green_cube_pos,     # Green Cube Position
            green_cube_rot,     # Green Cube Rotation
            eef_pos,            # End Effector Position
            eef_rot,            # End Effector Rotation
            finger,             # Finger Position: is the gripper open
            red_cube_to_eef,    # Distance from the red cube to the gripper  
            green_cube_to_eef,  # Distance from green cube to end effector
            red_to_green_cube,  # Distance from red to green cube
            joint_pos,          # Joint positions of the robot
            joint_vel,          # Joint Velocities 
            self.finger_target.unsqueeze(-1)  # Finger target: how hard the gripper squeezes when blocked by the cube
        ], dim=-1)

        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        
        # First collect the data required
        # 1. Positions of the cube and EEF with Gripper data
        eef_pos = self.get_tcp_pos() - self.scene.env_origins
        red_pos = self.red_cube.data.root_pos_w - self.scene.env_origins
        green_pos = self.green_cube.data.root_pos_w - self.scene.env_origins
        finger = self.robot.data.joint_pos[:, self.finger_id]
        
        # 2. Height of the cubes being manipulated 
        # red_cube_height = (red_pos[:, 2] - self.cube_spawn_z).clamp(min=0.0)
        red_cube_height = (red_pos[:, 2] - green_pos[:, 2]).clamp(min=0.0)
        green_cube_height = (green_pos[:, 2] - self.cube_spawn_z).clamp(min=0.0)
         
        # 2.5: Split distance into  XY and Z components  
        xy_align_thresh = 0.015 
        z_depth_thresh = 0.03   
        xy_dist_to_red = torch.norm(eef_pos[:, :2] - red_pos[:, :2], dim=-1)
        z_dist_to_red = torch.abs(eef_pos[:, 2] - red_pos[:, 2])
        
        # 3. Calculate the Euclidian distance between the two 3D Points
        dist_eef_from_red_cube = torch.norm(eef_pos - red_pos, dim=-1)
        is_gripper_open = (finger < 0.1).float()  # Will return 1.0 of close 0.0 if open
        
        # 4. Other Values 
        # How close is the gripper to the cube 
        # 0cm: 1.0  ; 6cm: 0.5 ; 12 cm: 0.0
        # is_gripper_close_enough = dist_eef_from_red_cube < 0.02
        is_gripper_close_enough = (xy_dist_to_red < xy_align_thresh) & (z_dist_to_red < z_depth_thresh)
        
        is_gripper_closed = finger > 0.3 
        is_gripper_open = finger < 0.1
        raw_gripper_fraction = finger / 0.7854
        # finger_joint: 0.0 = Gripper open ; 0.7854 = Gripper Closed
        # raw_proximity = 1.0 - (dist_eef_from_red_cube / 0.02)
        # proximity_weight = torch.clamp(raw_proximity, min=0.0, max=1.0)
        raw_proximity = 1.0 - (xy_dist_to_red / xy_align_thresh)
        proximity_weight = torch.clamp(raw_proximity, min=0.0, max=1.0)
        gripper_close_weight = torch.clamp(raw_gripper_fraction, min=0.0, max=1.0)   
        
        # ------- Stage 1: Reaching the Cube --------------
        # How far is the cube from the arm
        # We employ tanh to compress the distance between 0.0 and 1.0
        # This will allow us to calculate the reward accordingly:  low if far, high if close   
        # reach_reward = (1.0 - torch.tanh(dist_eef_from_red_cube / 0.3)) * is_gripper_open
        
        # Need to make sure the reach reward is more continous which cannot be achieved with is_gripper_open
        # reach_reward = (1.0 - torch.tanh(dist_eef_from_red_cube / 0.3)) * (1.0 - gripper_close_weight)
        # This also did not work as the reach reward does not taper off to make grasping lucrative
        
        # Trying to taper off the reward
        # reach_reward = (1.0 - torch.tanh(dist_eef_from_red_cube / 0.3)) * (1.0 - (is_gripper_close_enough * gripper_close_weight))
        # Wow what a suprise that this also didnt work....
        
        # Pointing down pays from the very first step. Without this the robot reaches the cube with a tilted gripper,
        # where grasping pays almost nothing, and gets stuck there
        eef_rot = matrix_from_quat(self.robot.data.body_quat_w[:, self.eef_id, :])
        # 0 deg: 1.0 ; 20 deg: 0.78 ; 45 deg: 0.25
        gripper_down = (-eef_rot[:, 2, 2]).clamp(0.0, 1.0) ** 4
        reach_reward = (1.0 - torch.tanh(dist_eef_from_red_cube / 0.3)) * (0.3 + 0.7 * gripper_down)
        
        # ------ Alignment: gripper pointing down and cube lying flat ------
        # Without this the robot holds the cube tilted, and it falls when released
        red_rot = matrix_from_quat(self.red_cube.data.root_quat_w)
        # Cosine of the cube tilt. Any face can point up, so take the best one
        cube_up = red_rot[:, 2, :].abs().max(dim=-1).values
        # 0 deg: 1.0 ; 45 deg: 0.0
        cube_flat = ((cube_up - 0.7071) / (1.0 - 0.7071)).clamp(0.0, 1.0)
        alignment = gripper_down * cube_flat

        # ------ Stage 2: Grasping -------------------------
        # Opening for a single step already drops the cube, so keeping the gripper commanded closed pays right away.
        # Without this the robot opens by chance too often to ever discover lifting
        hold_command = (self.finger_target > 0.0).float()
        grasp_reward = is_gripper_close_enough.float() * (gripper_close_weight * 2.0 + hold_command) * alignment
        
        # ------ Stage 3: Lifting --------------------------
        LIFT_TARGET = 0.1
        cube_distance_xy = torch.norm(red_pos[:, :2] - green_pos[:, :2],dim=-1)
        
        over_target = cube_distance_xy < 0.04
        is_grasped = (is_gripper_close_enough & is_gripper_closed).float()
        # lift_progress = torch.clamp(red_cube_height / LIFT_TARGET, min=0.0, max=1.0)
        
        lift_progress = torch.where(over_target,torch.ones_like(red_cube_height),torch.clamp(red_cube_height / LIFT_TARGET, 0.0, 1.0),)
        lift_reward = 5.0 * is_grasped * lift_progress * alignment
        lift_penalty = -2.0 * (red_cube_height > LIFT_TARGET).float()
        
        # ------ Stage 4: Carrying  -------------------------- 
        # carry_gate = (is_gripper_closed & (red_cube_height > 0.04)).float()
        carry_gate = (is_gripper_closed & ((red_cube_height > 0.03) | over_target)).float()
        carry_reward = carry_gate * torch.exp(-5.0 * cube_distance_xy) * 7.0 * alignment
        
        # ------ Stage 5: Placing ----------------------------
        target = 0.047
        cube_distance_z = torch.abs((red_pos[:, 2] - green_pos[:, 2]) - target)
        place_reward = (carry_gate * torch.exp(-10.0 * cube_distance_xy) * torch.exp(-20.0 * cube_distance_z) * 9.0 * alignment)
                
        # ------ Stage 6: Placed and Release -----------------
        is_placed = ((cube_distance_xy < 0.04)& (cube_distance_z < 0.02) & (finger < 0.1))
        # placement_quality = (torch.exp(-10.0 * cube_distance_xy) * torch.exp(-20.0 * cube_distance_z))
        
        # release_reward = 30.0 * is_placed.float()     
               
        # cube_up > 0.98 means the cube is tilted by less than about 11 deg
        on_target = (cube_distance_xy < 0.02) & (cube_distance_z < 0.006) & (cube_up > 0.98)
        # The fingers hold the cube at about 0.40, so opening pays from the very first step
        open_frac = 1.0 - torch.clamp(finger / 0.40, 0.0, 1.0)

        # Holding pays 24. Letting go is risky, so it pays much more, most when the arm keeps still
        arm_still = torch.exp(-0.5 * torch.sum(self.actions[:, :7] ** 2, dim=-1))
        # The fingers need several steps to open, so a single "open" command would pay almost nothing. Pay for the
        # command itself too, then every step the robot tries to let go is already better than holding
        open_command = (self.finger_target <= 0.0).float()
        release_reward = on_target.float() * (24.0 + 40.0 * open_command + 120.0 * open_frac * arm_still)

        # Remember placed states that are still held
        if self.cfg.placed_start_prob > 0.0 and self.common_step_counter % 10 == 0:
            self._save_placed_states(on_target & (finger > 0.35) & ~self.placed_start)
            
        # turn off the holding rewards once on target
        off_target = (~on_target).float()
        grasp_reward = grasp_reward * off_target
        lift_reward = lift_reward * off_target
        carry_reward = carry_reward * off_target
        place_reward = place_reward * off_target
        
        # Additional Rewards
        # 1. Introduce a time penalty, a small penalty to incentivise the robot to be fast
        # Without this the robot might stand still and keep on collecting reaching reward forever
        time_penalty = -0.05
        
        # Log Rewards for Tensorboard
        rewards = {
            "reach": reach_reward,
            "grasp": grasp_reward,
            "lift": lift_reward,
            "lift_penalty": lift_penalty,
            "carry": carry_reward,
            "place": place_reward,
            "release": release_reward
        }

        # Return all the rewards
        total_rewards = sum(rewards.values()) + time_penalty
        
        self.extras["log"] = {f"reward/{k}": v.mean() for k, v in rewards.items()}
        self.extras["log"]["gripper_tilt_deg"] = torch.rad2deg(torch.acos((-eef_rot[:, 2, 2]).clamp(-1.0, 1.0))).mean()
        self.extras["log"]["cube_lost"] = self.cube_lost.float().mean()
       
        # Only count episodes that started normally, the others start with the cube already placed
        # Share of the last 1000 normal attempts that ended with a stacked cube
        attempts = min(self.attempt_count, len(self.attempt_results))
        if attempts > 0:
            self.extras["log"]["success_rate"] = self.attempt_results[:attempts].mean()
       
        is_stacked = (on_target & (finger < 0.1)).float()
        normal = (~self.placed_start).float()
        self.extras["log"]["stacked"] = (is_stacked * normal).sum() / normal.sum().clamp(min=1.0)
       
        lined_up = (on_target.float() * normal).sum() / normal.sum().clamp(min=1.0)
        self.lined_up_rate = 0.99 * self.lined_up_rate + 0.01 * lined_up
        self.extras["log"]["lined_up"] = lined_up
       
        held = on_target & (finger > 0.3)
        if held.any():
            self.gripper_signal = 0.99 * self.gripper_signal + 0.01 * self.raw_gripper_action[held].mean()
        self.extras["log"]["gripper_signal"] = torch.as_tensor(self.gripper_signal)
        self.extras["log"]["stacked_placed_start"] = (is_stacked * (1.0 - normal)).sum() / (1.0 - normal).sum().clamp(min=1.0)
                
        if self.common_step_counter % 1000 == 0:
            # Highest value each reward can reach per step, used to scale the bars
            max_rewards = {"reach": 1.0, "grasp": 2.1, "lift": 5.0, "carry": 7.0, "place": 9.0, "release": 184.0}
            line = "-" * 46
            rows = [f"\n{line}", f" STEP {self.common_step_counter}", line]
            for name, value in rewards.items():
                mean = value.mean().item()
                row = f" {name:<13}{mean:>8.3f}"
                if name in max_rewards:
                    frac = min(max(mean / max_rewards[name], 0.0), 1.0)
                    row += f"  {'█' * round(frac * 10):░<10} {frac:>5.0%}"
                rows.append(row)
            stacked = self.extras["log"]["stacked"].item()
            rows += [
                line,
                f" {'TOTAL':<13}{total_rewards.mean().item():>8.3f}",
                f" {'STACKED':<13}{stacked:>8.1%}  of envs",
                line,
            ]
            print("\n".join(rows))

        # print(f"[INFO] Reward Collected: f{total_rewards}")
        return total_rewards         
    
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Time out
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        arm_ids = self._arm_joint_ids[:7]
        # Terminate if any joint goes out of safe range
        joint_pos = self.robot.data.joint_pos[:, arm_ids]
        limits = self.robot.data.soft_joint_pos_limits[:, arm_ids, :]

        # Needed to reset robots whose physics became unstable, otherwise rewards turn into NaN
        # The margin (rad) stops tiny overshoots from ending the episode
        margin = 0.1
        joint_out_of_range = (
            (joint_pos < limits[..., 0] - margin) | (joint_pos > limits[..., 1] + margin)
        ).any(dim=-1)

        # Terminate if either cube falls off the table
        red_cube_fell = self.red_cube.data.root_pos_w[:, 2] < 0.5
        green_cube_fell = self.green_cube.data.root_pos_w[:, 2] < 0.5
        
        # Terminate on success
        red_pos = self.red_cube.data.root_pos_w - self.scene.env_origins
        green_pos = self.green_cube.data.root_pos_w - self.scene.env_origins
        finger = self.robot.data.joint_pos[:, self.finger_id]
        gripper_open = finger < 0.1

        xy_dist = torch.norm(red_pos[:, :2] - green_pos[:, :2], dim=-1)
        z_dist = red_pos[:, 2] - green_pos[:, 2]
        success = (xy_dist < 0.04) & (z_dist > 0.02) & (z_dist < 0.08) & gripper_open
        
        # Terminate if the red cube is lost, the robot almost never goes back for it
        # A cube resting on the green one is not lost, so the gripper may move away after stacking
        on_green = (xy_dist < 0.04) & (z_dist > 0.03) & (z_dist < 0.06)
        eef_dist = torch.norm(self.get_tcp_pos() - self.red_cube.data.root_pos_w, dim=-1)
        self.cube_lost = (
            (self.episode_length_buf > self.cfg.lost_cube_grace_steps)
            & (eef_dist > self.cfg.lost_cube_distance)
            & ~on_green
        )

        terminated = joint_out_of_range | red_cube_fell | green_cube_fell | self.cube_lost
        
        # End the episode when the cube stayed stacked. This counts as a time-out and not as a failure,
        # so the expected future reward is still added
        cube_up = matrix_from_quat(self.red_cube.data.root_quat_w)[:, 2, :].abs().max(dim=-1).values
        is_stacked = (xy_dist < 0.02) & (torch.abs(z_dist - 0.047) < 0.006) & (cube_up > 0.98) & gripper_open
        self.stacked_steps = torch.where(is_stacked, self.stacked_steps + 1, 0)
        if self.cfg.success_hold_steps > 0:
            time_out = time_out | (self.stacked_steps >= self.cfg.success_hold_steps)
        time_out = time_out & ~terminated

        # Remember how each normal attempt ended
        ended = (terminated | time_out) & ~self.placed_start
        results = (is_stacked & ~terminated)[ended].float()
        if len(results) > 0:
            slots = (self.attempt_count + torch.arange(len(results), device=self.device)) % len(self.attempt_results)
            self.attempt_results[slots] = results
            self.attempt_count += len(results)

        return terminated, time_out
    
    def _save_placed_states(self, mask: torch.Tensor):
        ids = mask.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) == 0:
            return
        ids = ids[torch.randperm(len(ids), device=self.device)[:64]]
        red_pose = self.red_cube.data.root_pose_w[ids].clone()
        green_pose = self.green_cube.data.root_pose_w[ids].clone()
        red_pose[:, :3] -= self.scene.env_origins[ids]
        green_pose[:, :3] -= self.scene.env_origins[ids]
        rows = torch.cat([self.robot.data.joint_pos[ids], self.arm_target[ids], red_pose, green_pose], dim=-1)
        # Overwrite the oldest states when the buffer is full
        slots = (self.placed_count + torch.arange(len(ids), device=self.device)) % self.cfg.placed_buffer_size
        self.placed_buffer[slots] = rows
        self.placed_count += len(ids)

    def _start_from_placed_states(self, env_ids: torch.Tensor):
        available = min(self.placed_count, self.cfg.placed_buffer_size)
        rows = self.placed_buffer[torch.randint(available, (len(env_ids),), device=self.device)]
        n = self.robot.num_joints
        joint_pos, arm_target, red_pose, green_pose = rows.split([n, 7, 7, 7], dim=-1)

        # Random finger opening between fully open and gripping
        joint_pos = joint_pos.clone()
        finger = sample_uniform(0.0, 0.40, (len(env_ids), 1), device=self.device)
        joint_pos[:, self.finger_joint_id] = finger
        joint_pos[:, self._mimic_joint_ids] = finger * self._mimic_ratios.unsqueeze(0)

        self.robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=env_ids)
        self.robot.set_joint_position_target(joint_pos, env_ids=env_ids)
        self.arm_target[env_ids] = arm_target
        self.finger_target[env_ids] = finger.squeeze(-1)

        for obj, pose in ((self.red_cube, red_pose), (self.green_cube, green_pose)):
            pose = pose.clone()
            pose[:, :3] += self.scene.env_origins[env_ids]
            obj.write_root_pose_to_sim(pose, env_ids=env_ids)
            obj.write_root_velocity_to_sim(torch.zeros(len(env_ids), 6, device=self.device), env_ids=env_ids)

    def _reset_idx(self, env_ids: Sequence[int] | None):
        super()._reset_idx(env_ids)
        
        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = self.robot.data.default_joint_vel[env_ids]
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        
        self.robot.set_joint_position_target(joint_pos, env_ids=env_ids)
        self.arm_target[env_ids] = joint_pos[:, self.arm_joint_ids]
        self.finger_target[env_ids] = joint_pos[:, self.finger_id]
    
        root_state = self.robot.data.default_root_state[env_ids].clone()        
        root_state[:, :3] += self.scene.env_origins[env_ids]
        self.robot.write_root_pose_to_sim(root_state[:, :7], env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids=env_ids)

        def _reset_rigid_with_noise(obj, env_ids):
            state = obj.data.default_root_state[env_ids].clone()
            state[:, :3] += self.scene.env_origins[env_ids]
            
            # Providing random offset to the cube positions
            state[:, :2] += sample_uniform(-0.05, 0.05, (len(env_ids), 2), device=self.device)
            
            obj.write_root_pose_to_sim(state[:, :7], env_ids=env_ids)
            obj.write_root_velocity_to_sim(state[:, 7:], env_ids=env_ids)

        _reset_rigid_with_noise(self.red_cube, env_ids)
        _reset_rigid_with_noise(self.green_cube, env_ids)
        
        # -------- DEBUG ------------
        red_cube_pos = self.red_cube.data.root_pose_w[env_ids]
        green_cube_pos = self.green_cube.data.root_pose_w[env_ids]
        
        dist = torch.norm(red_cube_pos - green_cube_pos, dim=-1)
        
        if (dist < 0.06).any():
            print(f"[WARNING] Cubes spawned too close! min dist={dist.min():.3f}m")

        # Start some episodes with the cube already placed, so the policy learns to open and stay still
        env_ids = torch.as_tensor(env_ids, device=self.device)
        self.gripper_close[env_ids] = False
        self.gripper_wait[env_ids] = 0
        self.placed_start[env_ids] = False
        self.stacked_steps[env_ids] = 0
        self.move_up_steps[env_ids] = 0
        # Only once enough robots line up the cube by themselves. A single lucky placement at the very beginning would
        # otherwise start them too early, and the robot would only learn the practice and never to reach the cube
        practice_ready = self.placed_count > 0 and self.lined_up_rate >= self.cfg.placed_start_lined_up
        if practice_ready and self.cfg.placed_start_prob > 0.0:
            chosen = env_ids[torch.rand(len(env_ids), device=self.device) < self.cfg.placed_start_prob]
            if len(chosen) > 0:
                self.placed_start[chosen] = True
                self._start_from_placed_states(chosen)  
                

