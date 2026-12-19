"""单臂 NERO 强化学习主任务：NeroPickCube-v1（抓起方块移到目标位置）。"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import sapien
import torch
from mani_skill.utils.structs.pose import Pose

from nero_sim.config import CUBE_HALF_SIZE, MAT_HEIGHT
from nero_sim.robots.nero import NERO
from nero_sim.tasks.base import (
    NeroTabletopBaseEnv,
    make_top_camera_config,
    make_wrist_camera_config,
    sample_yaw_quaternions,
)
from nero_sim.tasks.objects import build_cube, build_goal_sphere, build_table_and_mat


class NeroPickCubeEnv(NeroTabletopBaseEnv):
    """NERO 单臂抓起桌面红块并移至三维目标点的 RL 基准任务。"""

    SUPPORTED_ROBOTS: ClassVar[list[str]] = [NERO.uid]
    agent: NERO

    cube_x_range = (0.30, 0.48)
    cube_y_range = (-0.16, 0.16)
    goal_x_range = (0.30, 0.48)
    goal_y_range = (-0.16, 0.16)
    goal_z_range = (0.10, 0.28)
    goal_thresh = 0.025

    def __init__(self, *args, robot_uids: str = NERO.uid, **kwargs):
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sensor_configs(self):
        return [
            make_top_camera_config(eye=[0.96, 0.0, 0.62], target=[0.38, 0.0, 0.06]),
            make_wrist_camera_config("wrist", self.agent.gripper_base_link),
        ]

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[0.0, 0.0, 0.0]))

    def _load_scene(self, options: dict):
        self.table, self.work_mat = build_table_and_mat(self.scene)
        self.cube = build_cube(self.scene, name="cube")
        self.goal_site = build_goal_sphere(self.scene, name="goal_site", radius=self.goal_thresh)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            rest_qpos = torch.tensor(
                self.agent.keyframes["rest"].qpos, dtype=torch.float32, device=self.device
            ).unsqueeze(0).repeat(b, 1)
            noise_std = self.robot_init_qpos_noise + (0.02 if self.domain_randomization else 0.0)
            if noise_std > 0.0:
                rest_qpos[:, :7] += torch.randn((b, 7), device=self.device) * noise_std
            self.agent.reset(rest_qpos)

            cx = torch.rand((b,)) * (self.cube_x_range[1] - self.cube_x_range[0]) + self.cube_x_range[0]
            cy = torch.rand((b,)) * (self.cube_y_range[1] - self.cube_y_range[0]) + self.cube_y_range[0]
            cz = torch.full((b,), MAT_HEIGHT + CUBE_HALF_SIZE)
            cq = sample_yaw_quaternions(b, -np.pi / 4.0, np.pi / 4.0, self.device)
            self.cube.set_pose(Pose.create_from_pq(torch.stack([cx, cy, cz], dim=-1), cq))

            gx = torch.rand((b,)) * (self.goal_x_range[1] - self.goal_x_range[0]) + self.goal_x_range[0]
            gy = torch.rand((b,)) * (self.goal_y_range[1] - self.goal_y_range[0]) + self.goal_y_range[0]
            gz = torch.rand((b,)) * (self.goal_z_range[1] - self.goal_z_range[0]) + self.goal_z_range[0]
            self.goal_site.set_pose(Pose.create_from_pq(torch.stack([gx, gy, gz], dim=-1)))

    def _get_obs_agent(self):
        qpos = self.agent.get_state_8d()
        if self.domain_randomization:
            qpos = qpos + torch.randn_like(qpos) * 0.003
        return {
            "qpos": qpos,
            "qvel": self.agent.robot.get_qvel()[:, self.agent._state_indices],
        }

    def _get_obs_extra(self, info: dict) -> dict[str, Any]:
        obs = {
            "is_grasped": info["is_grasped"],
            "tcp_pose": self.agent.tcp_pose.raw_pose,
            "goal_pos": self.goal_site.pose.p,
        }
        if "state" in self.obs_mode:
            obs.update(
                obj_pose=self.cube.pose.raw_pose,
                tcp_to_obj_pos=self.cube.pose.p - self.agent.tcp_pos,
                obj_to_goal_pos=self.goal_site.pose.p - self.cube.pose.p,
            )
        return obs

    def evaluate(self) -> dict[str, torch.Tensor]:
        is_obj_placed = (
            torch.linalg.norm(self.goal_site.pose.p - self.cube.pose.p, axis=1)
            <= self.goal_thresh
        )
        is_grasped = self.agent.is_grasping(self.cube)
        is_robot_static = self.agent.is_static(0.2)
        return {
            "success": is_obj_placed & is_robot_static,
            "is_obj_placed": is_obj_placed,
            "is_robot_static": is_robot_static,
            "is_grasped": is_grasped,
        }

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict) -> torch.Tensor:
        tcp_to_obj_dist = torch.linalg.norm(self.cube.pose.p - self.agent.tcp_pos, axis=1)
        reaching_reward = 1.0 - torch.tanh(5.0 * tcp_to_obj_dist)
        reward = reaching_reward

        is_grasped = info["is_grasped"]
        reward = reward + is_grasped.float()

        obj_to_goal_dist = torch.linalg.norm(self.goal_site.pose.p - self.cube.pose.p, axis=1)
        place_reward = 1.0 - torch.tanh(5.0 * obj_to_goal_dist)
        reward = reward + place_reward * is_grasped.float()

        qvel_norm = torch.linalg.norm(
            self.agent.robot.get_qvel()[:, self.agent._arm_joint_indices], axis=1
        )
        static_reward = 1.0 - torch.tanh(5.0 * qvel_norm)
        reward = reward + static_reward * info["is_obj_placed"].float()

        reward[info["success"]] = 5.0
        return reward

    def compute_normalized_dense_reward(
        self, obs: Any, action: torch.Tensor, info: dict
    ) -> torch.Tensor:
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 5.0
