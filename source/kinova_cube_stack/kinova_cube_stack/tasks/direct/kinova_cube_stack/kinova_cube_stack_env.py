# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import sample_uniform

from .kinova_cube_stack_env_cfg import KinovaCubeStackEnvCfg


class KinovaCubeStackEnv(DirectRLEnv):
    cfg: KinovaCubeStackEnvCfg

    def __init__(self, cfg: KinovaCubeStackEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        print("=== JOINT NAMES ===", self.robot.data.joint_names)


    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        self.red_cube = RigidObject(self.cfg.red_cube_cfg)
        self.green_cube = RigidObject(self.cfg.green_cube_cfg)
        
        spawn_ground_plane("/World/ground", GroundPlaneCfg())

        self.cfg.table_cfg.func(
            "/World/envs/env_0/Table",
            self.cfg.table_cfg,
            translation=(0.0, 0.0, 0.81)
        )

        self.scene.clone_environments(copy_from_source=False)
        
        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["red_cube"] = self.red_cube
        self.scene.rigid_objects["green_cube"] = self.green_cube
        
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0)
        
        light_cfg.func("/World/Light", light_cfg)
    
    
    
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        pass
    
    def _apply_action(self) -> None:
        pass
    
    def _get_observations(self) -> dict:
        obs = torch.zeros((self.num_envs, self.cfg.observation_space), device=self.device)
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        super()._reset_idx(env_ids)
        
        # Reset the Red cube 
        red_state = self.red_cube.data.default_root_state[env_ids].clone()
        # default_root_state[:, :3] is the local-frame pos from init_state.pos
        # Add env origin so each clone places the cube correctly in world space
        red_state[:, :3] += self.scene.env_origins[env_ids]
        self.red_cube.write_root_pose_to_sim(red_state[:, :7], env_ids=env_ids)
        self.red_cube.write_root_velocity_to_sim(red_state[:, 7:], env_ids=env_ids)
        
        # Reset the Green Cube
        green_state = self.green_cube.data.default_root_state[env_ids].clone()
        green_state[:, :3] += self.scene.env_origins[env_ids]
        self.green_cube.write_root_pose_to_sim(green_state[:, :7], env_ids=env_ids)
        self.green_cube.write_root_velocity_to_sim(green_state[:, 7:], env_ids=env_ids)

