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
        self.camera = Camera(self.cfg.camera_cfg)
        
        spawn_ground_plane("/World/ground", GroundPlaneCfg())
        self.scene.clone_environments(copy_from_source=False)
        self.cfg.table_cfg.func(
            "/World/envs/env_.*/ThorTable",
            self.cfg.table_cfg,
            translation=(0.0, 0.0, 0.81),
        )
        
        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["red_cube"] = self.red_cube
        self.scene.rigid_objects["green_cube"] = self.green_cube
        self.scene.sensors["camera"] = self.camera

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0)
        
        light_cfg.func("/World/Light", light_cfg)
    
    
    
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        pass
    
    def _apply_action(self) -> None:
        pass
    
    def _get_observations(self) -> dict:
        # Get the Camera observations from (N, H, W, 4) i.e RGBA channels to  in (N, H, W, 3) i.e RGB Channel
        # where N = Number of Environments, H = height, W = Width, and :3 removes the Alpha channel
        rgb = self.camera.data.output["rgb"][..., :3]
        depth = self.camera.data.output["distance_to_image_plane"]
        
        obs = torch.zeros((self.num_envs, self.cfg.observation_space), device=self.device)
        # return {"policy": obs}
        return {"policy": obs, "rgb": rgb, "depth": depth}

    

    def _get_rewards(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        super()._reset_idx(env_ids)
        
        def _reset_rigid(obj, env_ids):
            state = obj.data.default_root_state[env_ids].clone()
            state[:, :3] += self.scene.env_origins[env_ids]
            obj.write_root_pose_to_sim(state[:, :7], env_ids=env_ids)
            obj.write_root_velocity_to_sim(state[:, 7:], env_ids=env_ids)

        _reset_rigid(self.red_cube, env_ids)
        _reset_rigid(self.green_cube, env_ids)


