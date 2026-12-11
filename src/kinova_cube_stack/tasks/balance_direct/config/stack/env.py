# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, sample_uniform

from .env_cfg import KinovaCubeStackEnvCfg


class KinovaCubeStackEnv(DirectRLEnv):
    cfg: KinovaCubeStackEnvCfg

    def __init__(self, cfg: KinovaCubeStackEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Scene entities (spawned + cloned by the scene from KinovaSceneCfg)
        self.robot = self.scene["robot"]
        self.red_cube = self.scene["red_cube"]
        self.green_cube = self.scene["green_cube"]

        self.arm_joint_ids = list(range(7))
        self.finger_joint_id = [7]
        self.controlled_joint_ids = list(range(8))

        # Find the end effector body
        self.eef_id = self.robot.find_bodies("end_effector_link")[0][0]

        # Find the finger joint
        self.finger_id = self.robot.find_joints("finger_joint")[0][0]

        # Default spawn height for cubes
        self.cube_spawn_z = self.red_cube.data.default_root_pose.torch[0, 2]

        self._arm_joint_ids, _ = self.robot.find_joints(
            ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "joint_7", "finger_joint"]
        )

        self._mimic_joint_ids = [8, 9, 10, 11, 12, 13, 14]
        self._mimic_ratios = torch.tensor([1.0, 0.0, 0.0, -1.0, 1.0, -1.0, -1.0], device=self.device)
        self._actions = torch.zeros(self.num_envs, 8, device=self.device)
        self.delta_joint_pos = torch.zeros(self.num_envs, 8, device=self.device)

        # Offset to the tool centre point, as end_effector_link can't be used as the measuring point
        self.tcp_offset = torch.tensor([0.0, 0.0, 0.15], device=self.device)

    def get_tcp_pos(self):
        # Flange position and orientation in world frame
        flange_pos = self.robot.data.body_pos_w.torch[:, self.eef_id, :]
        flange_orient = self.robot.data.body_quat_w.torch[:, self.eef_id, :]

        # Offset in the local gripper frame, expanded to (N, 3)
        local_offset = self.tcp_offset.unsqueeze(0).expand(self.num_envs, -1)

        # Rotate the local offset into the world frame and add it to the flange position
        world_offset = quat_apply(flange_orient, local_offset)
        return flange_pos + world_offset

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        # Actions come raw from the policy, so scale them down. This keeps the robot
        # making small, controlled movements instead of snapping to extreme positions.
        self.actions = actions.clone().clamp(-1.0, 1.0)
        self.delta_joint_pos = self.actions * 0.05

    def _apply_action(self) -> None:
        # Current joint positions + delta
        current_joint_pos = self.robot.data.joint_pos.torch[:, self.controlled_joint_ids]
        target_joint_pos = current_joint_pos + self.delta_joint_pos

        # Clamp to soft limits (only for joints that have finite limits)
        limits = self.robot.data.soft_joint_pos_limits.torch[:, self.controlled_joint_ids, :]
        has_limits = torch.isfinite(limits).all(dim=-1)  # (N, 8) bool

        clamped = target_joint_pos.clamp(limits[..., 0], limits[..., 1])
        target_joint_pos = torch.where(has_limits, clamped, target_joint_pos)

        self.robot.set_joint_position_target_index(
            target=target_joint_pos,
            joint_ids=self.controlled_joint_ids,
        )

        finger_target = target_joint_pos[:, 7:8]  # (N, 1)
        mimic_targets = finger_target * self._mimic_ratios.unsqueeze(0)  # (N, 7)
        self.robot.set_joint_position_target_index(
            target=mimic_targets,
            joint_ids=self._mimic_joint_ids,
        )

    def _get_observations(self) -> dict:
        # N = number of environments

        # ---- End effector (TCP) pose, relative to the env origin ----
        eef_pos = self.get_tcp_pos() - self.scene.env_origins  # (N, 3)
        eef_rot = self.robot.data.body_quat_w.torch[:, self.eef_id, :]  # (N, 4)

        # ---- Cube poses; positions are made relative to the env origin ----
        red_cube_pos = self.red_cube.data.root_pos_w.torch - self.scene.env_origins  # (N, 3)
        red_cube_rot = self.red_cube.data.root_quat_w.torch  # (N, 4)
        green_cube_pos = self.green_cube.data.root_pos_w.torch - self.scene.env_origins  # (N, 3)
        green_cube_rot = self.green_cube.data.root_quat_w.torch  # (N, 4)

        # ---- Relative vectors ----
        red_to_green_cube = red_cube_pos - green_cube_pos  # (N, 3)
        green_cube_to_eef = green_cube_pos - eef_pos  # (N, 3)
        red_cube_to_eef = red_cube_pos - eef_pos  # (N, 3)

        # ---- Gripper state ----
        finger = self.robot.data.joint_pos.torch[:, self.finger_id].unsqueeze(-1)  # (N, 1)

        # ---- Joint positions / velocities (arm + finger) ----
        joint_pos = self.robot.data.joint_pos.torch[:, self._arm_joint_ids]  # (N, 8)
        joint_vel = self.robot.data.joint_vel.torch[:, self._arm_joint_ids]  # (N, 8)

        # ---- One flat vector per env: 3+4+3+4+3+4+1+3+3+3+8+8 = 47 ----
        obs = torch.cat(
            [
                red_cube_pos,  # Red cube position
                red_cube_rot,  # Red cube rotation
                green_cube_pos,  # Green cube position
                green_cube_rot,  # Green cube rotation
                eef_pos,  # End effector position
                eef_rot,  # End effector rotation
                finger,  # Finger position (is the gripper open)
                red_cube_to_eef,  # Red cube relative to the gripper
                green_cube_to_eef,  # Green cube relative to the gripper
                red_to_green_cube,  # Red cube relative to green cube
                joint_pos,  # Joint positions
                joint_vel,  # Joint velocities
            ],
            dim=-1,
        )

        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        # 1. Positions of the cubes and EEF, plus gripper state
        eef_pos = self.get_tcp_pos() - self.scene.env_origins
        red_pos = self.red_cube.data.root_pos_w.torch - self.scene.env_origins
        finger = self.robot.data.joint_pos.torch[:, self.finger_id]

        # 2. Height of the red cube above its spawn height
        red_cube_height = (red_pos[:, 2] - self.cube_spawn_z).clamp(min=0.0)

        # 2.5 Split distance into XY and Z components
        xy_align_thresh = 0.015
        z_depth_thresh = 0.03
        xy_dist_to_red = torch.norm(eef_pos[:, :2] - red_pos[:, :2], dim=-1)
        z_dist_to_red = torch.abs(eef_pos[:, 2] - red_pos[:, 2])

        # 3. Euclidean distance between EEF and red cube
        dist_eef_from_red_cube = torch.norm(eef_pos - red_pos, dim=-1)

        # 4. Gripper state
        # finger_joint: 0.0 = gripper open ; 0.7854 = gripper closed
        is_gripper_close_enough = (xy_dist_to_red < xy_align_thresh) & (z_dist_to_red < z_depth_thresh)
        is_gripper_closed = finger > 0.3
        raw_gripper_fraction = finger / 0.7854
        gripper_close_weight = torch.clamp(raw_gripper_fraction, min=0.0, max=1.0)

        # ------- Stage 1: reaching the cube -------
        # tanh compresses the distance into [0, 1]: low if far, high if close
        reach_reward = 1.0 - torch.tanh(dist_eef_from_red_cube / 0.3)

        # ------- Stage 2: grasping -------
        grasp_reward = is_gripper_close_enough.float() * gripper_close_weight * 2.0

        # ------- Stage 3: lifting -------
        LIFT_TARGET = 0.1
        is_grasped = (is_gripper_close_enough & is_gripper_closed).float()
        lift_progress = torch.clamp(red_cube_height / LIFT_TARGET, min=0.0, max=1.0)
        lift_reward = 5.0 * is_grasped * lift_progress
        lift_penalty = -2.0 * (red_cube_height > LIFT_TARGET).float()

        # Small time penalty so the robot doesn't idle and farm the reach reward
        time_penalty = -0.05

        rewards = {
            "reach": reach_reward,
            "grasp": grasp_reward,
            "lift": lift_reward,
            "lift_penalty": lift_penalty,
        }
        total_rewards = sum(rewards.values()) + time_penalty

        if self.common_step_counter % 1000 == 0:
            print(
                f"\n[STEP {self.common_step_counter:>6}] "
                f"Reach={reach_reward.mean():.3f} | "
                f"Grasp={grasp_reward.mean():.3f} | "
                f"Lift={lift_reward.mean():.3f} | "
                f"Lift Penalty={lift_penalty.mean():.3f} | "
                f"Total={total_rewards.mean().item():.3f}"
            )

        return total_rewards

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Time out
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        # Terminate if any joint goes out of its soft range
        joint_pos = self.robot.data.joint_pos.torch[:, self._arm_joint_ids]
        limits = self.robot.data.soft_joint_pos_limits.torch[:, self._arm_joint_ids, :]
        joint_out_of_range = ((joint_pos < limits[..., 0]) | (joint_pos > limits[..., 1])).any(dim=-1)

        # Terminate if either cube falls off the table
        red_cube_fell = self.red_cube.data.root_pos_w.torch[:, 2] < 0.5
        green_cube_fell = self.green_cube.data.root_pos_w.torch[:, 2] < 0.5

        # Terminate on success
        red_pos = self.red_cube.data.root_pos_w.torch - self.scene.env_origins
        green_pos = self.green_cube.data.root_pos_w.torch - self.scene.env_origins

        xy_dist = torch.norm(red_pos[:, :2] - green_pos[:, :2], dim=-1)
        z_dist = red_pos[:, 2] - green_pos[:, 2]
        success = (xy_dist < 0.04) & (z_dist > 0.02) & (z_dist < 0.08)

        terminated = joint_out_of_range | red_cube_fell | green_cube_fell | success
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        # ---- Robot joints ----
        joint_pos = self.robot.data.default_joint_pos.torch[env_ids].clone()
        joint_vel = self.robot.data.default_joint_vel.torch[env_ids].clone()
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)
        self.robot.set_joint_position_target_index(target=joint_pos, env_ids=env_ids)
        self.delta_joint_pos[env_ids] = 0.0

        # ---- Robot root ----
        root_pose = self.robot.data.default_root_pose.torch[env_ids].clone()
        root_pose[:, :3] += self.scene.env_origins[env_ids]
        root_vel = self.robot.data.default_root_vel.torch[env_ids].clone()
        self.robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=env_ids)

        # ---- Cubes, with a random XY offset ----
        def _reset_rigid_with_noise(obj, env_ids):
            pose = obj.data.default_root_pose.torch[env_ids].clone()
            vel = obj.data.default_root_vel.torch[env_ids].clone()
            pose[:, :3] += self.scene.env_origins[env_ids]
            pose[:, :2] += sample_uniform(-0.05, 0.05, (len(env_ids), 2), device=self.device)
            obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
            obj.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)

        _reset_rigid_with_noise(self.red_cube, env_ids)
        _reset_rigid_with_noise(self.green_cube, env_ids)

        # -------- DEBUG: warn if cubes spawn too close (position-only distance) --------
        red_cube_pos = self.red_cube.data.root_pos_w.torch[env_ids]
        green_cube_pos = self.green_cube.data.root_pos_w.torch[env_ids]
        dist = torch.norm(red_cube_pos - green_cube_pos, dim=-1)
        if (dist < 0.06).any():
            print(f"[WARNING] Cubes spawned too close! min dist={dist.min():.3f}m")