"""单臂 NERO 模仿学习与 VLA 主任务：NeroPickPlaceBin-v1（抓取入盒）。"""

from __future__ import annotations

from typing import Any, ClassVar

import sapien
import torch
from mani_skill.utils.structs.pose import Pose

from nero_sim.config import (
    BIN_BOTTOM_THICKNESS,
    BIN_OUTER_SIZE,
    BIN_WALL_THICKNESS,
    CUBE_HALF_SIZE,
    MAT_HEIGHT,
)
from nero_sim.robots.nero import NERO
from nero_sim.tasks.base import (
    NeroTabletopBaseEnv,
    make_top_camera_config,
    make_wrist_camera_config,
    sample_yaw_quaternions,
)
from nero_sim.tasks.objects import build_bin, build_cube, build_table_and_mat


class NeroPickPlaceBinEnv(NeroTabletopBaseEnv):
    """NERO 单臂抓取桌面方块放入目标料盒的标准操作任务。"""

    SUPPORTED_ROBOTS: ClassVar[list[str]] = [NERO.uid]
    agent: NERO

    cube_x_range = (0.33, 0.45)
    cube_y_range = (0.06, 0.18)
    bin_x_range = (0.33, 0.43)
    bin_y_range = (-0.18, -0.08)
    retreat_dist = 0.065

    def __init__(self, *args, robot_uids: str = NERO.uid, **kwargs):
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sensor_configs(self):
        return [
            make_top_camera_config(eye=[0.96, 0.0, 0.62], target=[0.38, 0.0, 0.05]),
            make_wrist_camera_config("wrist", self.agent.gripper_base_link),
        ]

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[0.0, 0.0, 0.0]))

    def _load_scene(self, options: dict):
        self.table, self.work_mat = build_table_and_mat(self.scene)
        self.cube = build_cube(self.scene, name="cube")
        self.bin = build_bin(self.scene, name="target_bin")

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            rest_qpos = torch.tensor(
                self.agent.keyframes["rest"].qpos, dtype=torch.float32, device=self.device
            ).unsqueeze(0).repeat(b, 1)
            noise_std = self.robot_init_qpos_noise + (0.015 if self.domain_randomization else 0.0)
            if noise_std > 0.0:
                rest_qpos[:, :7] += torch.randn((b, 7), device=self.device) * noise_std
            self.agent.reset(rest_qpos)

            cx = torch.rand((b,)) * (self.cube_x_range[1] - self.cube_x_range[0]) + self.cube_x_range[0]
            cy = torch.rand((b,)) * (self.cube_y_range[1] - self.cube_y_range[0]) + self.cube_y_range[0]
            cz = torch.full((b,), MAT_HEIGHT + CUBE_HALF_SIZE)
            cq = sample_yaw_quaternions(b, -0.35, 0.35, self.device)
            self.cube.set_pose(Pose.create_from_pq(torch.stack([cx, cy, cz], dim=-1), cq))

            bx = torch.rand((b,)) * (self.bin_x_range[1] - self.bin_x_range[0]) + self.bin_x_range[0]
            by = torch.rand((b,)) * (self.bin_y_range[1] - self.bin_y_range[0]) + self.bin_y_range[0]
            bz = torch.full((b,), MAT_HEIGHT)
            self.bin.set_pose(Pose.create_from_pq(torch.stack([bx, by, bz], dim=-1)))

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
            "bin_pos": self.bin.pose.p,
        }
        if "state" in self.obs_mode:
            obs.update(
                obj_pose=self.cube.pose.raw_pose,
                tcp_to_obj_pos=self.cube.pose.p - self.agent.tcp_pos,
                obj_to_bin_pos=self.bin.pose.p - self.cube.pose.p,
            )
        return obs

    def evaluate(self) -> dict[str, torch.Tensor]:
        c_pos = self.cube.pose.p
        b_pos = self.bin.pose.p
        inner_hx = BIN_OUTER_SIZE[0] / 2.0 - BIN_WALL_THICKNESS - CUBE_HALF_SIZE * 0.4
        inner_hy = BIN_OUTER_SIZE[1] / 2.0 - BIN_WALL_THICKNESS - CUBE_HALF_SIZE * 0.4
        in_bin_xy = (torch.abs(c_pos[:, 0] - b_pos[:, 0]) <= inner_hx) & (
            torch.abs(c_pos[:, 1] - b_pos[:, 1]) <= inner_hy
        )
        expected_z = MAT_HEIGHT + BIN_BOTTOM_THICKNESS + CUBE_HALF_SIZE
        on_bin_floor = torch.abs(c_pos[:, 2] - expected_z) <= 0.015
        is_grasped = self.agent.is_grasping(self.cube)
        grip_open = self.agent.get_gripper_opening() > 0.025
        ee_dist = torch.linalg.norm(self.agent.tcp_pos - c_pos, axis=1)
        retreated = ee_dist > self.retreat_dist
        cube_speed = torch.linalg.norm(self.cube.linear_velocity, axis=1)
        cube_settled = cube_speed < 0.08
        success = in_bin_xy & on_bin_floor & (~is_grasped) & grip_open & retreated & cube_settled
        return {
            "success": success,
            "in_bin_xy": in_bin_xy,
            "on_bin_floor": on_bin_floor,
            "is_grasped": is_grasped,
            "ee_dist": ee_dist,
        }

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict) -> torch.Tensor:
        tcp_to_obj = torch.linalg.norm(self.cube.pose.p - self.agent.tcp_pos, axis=1)
        reward = 1.0 - torch.tanh(5.0 * tcp_to_obj)

        is_grasped = info["is_grasped"]
        reward = reward + is_grasped.float()

        target_pt = self.bin.pose.p.clone()
        target_pt[:, 2] = MAT_HEIGHT + BIN_BOTTOM_THICKNESS + CUBE_HALF_SIZE
        obj_to_bin = torch.linalg.norm(self.cube.pose.p - target_pt, axis=1)
        reward = reward + (1.0 - torch.tanh(5.0 * obj_to_bin)) * (
            is_grasped | info["in_bin_xy"]
        ).float()

        reward = reward + info["in_bin_xy"].float() * info["on_bin_floor"].float()
        reward[info["success"]] = 5.0
        return reward

    def compute_normalized_dense_reward(
        self, obs: Any, action: torch.Tensor, info: dict
    ) -> torch.Tensor:
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 5.0
