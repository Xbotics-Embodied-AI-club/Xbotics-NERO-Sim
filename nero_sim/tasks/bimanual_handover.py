"""双臂 NERO 跨区接力放盘任务：NeroBimanualHandover-v1。

两台 NERO 7-DoF 机械臂并排部署在桌面（y = ±0.26 m，间距 52 cm），复用同一份 NERO Agent 与
URDF（通过 ManiSkill3 MultiAgent 组合）。左臂从左区抓取红块放至中央交接垫并撤离，右臂接手
放入右侧随机位姿的陶瓷圆盘并撤离。
"""

from __future__ import annotations

from typing import Any, ClassVar

import sapien
import torch
from mani_skill.agents.multi_agent import MultiAgent
from mani_skill.utils.structs.pose import Pose

from nero_sim.config import (
    CUBE_HALF_SIZE,
    HANDOVER_PAD_HEIGHT,
    HANDOVER_XY,
    LEFT_BASE_Y,
    MAT_HEIGHT,
    PLATE_BASE_HEIGHT,
    RIGHT_BASE_Y,
)
from nero_sim.robots.nero import NERO
from nero_sim.robots.nero_bimanual import BIMANUAL_ROBOT_UIDS, concat_bimanual_state
from nero_sim.tasks.base import (
    NeroTabletopBaseEnv,
    make_top_camera_config,
    make_wrist_camera_config,
    sample_yaw_quaternions,
)
from nero_sim.tasks.objects import (
    build_ceramic_plate,
    build_cube,
    build_handover_pad,
    build_table_and_mat,
)


class NeroBimanualHandoverEnv(NeroTabletopBaseEnv):
    """双臂 NERO 跨区接力放盘环境（16 维状态/动作 + 3 路相机）。"""

    SUPPORTED_ROBOTS: ClassVar[list[tuple[str, str]]] = [BIMANUAL_ROBOT_UIDS]
    agent: MultiAgent[tuple[NERO, NERO]]

    cube_x_range = (0.34, 0.45)
    cube_y_range = (0.19, 0.31)
    plate_x_range = (0.34, 0.44)
    plate_y_range = (-0.30, -0.19)
    yaw_range = (-0.35, 0.35)
    plate_xy_tol = 0.060
    z_tol = 0.012
    retreat_dist = 0.080

    def __init__(self, *args, robot_uids=BIMANUAL_ROBOT_UIDS, **kwargs):
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def left_agent(self) -> NERO:
        return self.agent.agents[0]

    @property
    def right_agent(self) -> NERO:
        return self.agent.agents[1]

    @property
    def _default_sensor_configs(self):
        return [
            make_top_camera_config(eye=[1.16, 0.0, 0.72], target=[0.36, 0.0, 0.05], fov_deg=54.0),
            make_wrist_camera_config("wrist_left", self.left_agent.gripper_base_link),
            make_wrist_camera_config("wrist_right", self.right_agent.gripper_base_link),
        ]

    def _load_agent(self, options: dict):
        super()._load_agent(
            options,
            [
                sapien.Pose(p=[0.0, LEFT_BASE_Y, 0.0]),
                sapien.Pose(p=[0.0, RIGHT_BASE_Y, 0.0]),
            ],
        )

    def _load_scene(self, options: dict):
        self.table, self.work_mat = build_table_and_mat(self.scene)
        self.handover_pad = build_handover_pad(self.scene, name="handover_pad")
        self.cube = build_cube(self.scene, name="cube_red")
        self.plate = build_ceramic_plate(self.scene, name="plate")
        self._handover_reached = torch.zeros(
            (self.num_envs,), dtype=torch.bool, device=self.device
        )

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            noise_std = self.robot_init_qpos_noise + (0.015 if self.domain_randomization else 0.0)
            for arm in (self.left_agent, self.right_agent):
                rest_qpos = torch.tensor(
                    arm.keyframes["rest"].qpos, dtype=torch.float32, device=self.device
                ).unsqueeze(0).repeat(b, 1)
                if noise_std > 0.0:
                    rest_qpos[:, :7] += torch.randn((b, 7), device=self.device) * noise_std
                arm.reset(rest_qpos)

            cx = torch.rand((b,)) * (self.cube_x_range[1] - self.cube_x_range[0]) + self.cube_x_range[0]
            cy = torch.rand((b,)) * (self.cube_y_range[1] - self.cube_y_range[0]) + self.cube_y_range[0]
            cz = torch.full((b,), MAT_HEIGHT + CUBE_HALF_SIZE)
            cq = sample_yaw_quaternions(b, self.yaw_range[0], self.yaw_range[1], self.device)
            self.cube.set_pose(Pose.create_from_pq(torch.stack([cx, cy, cz], dim=-1), cq))

            px = torch.rand((b,)) * (self.plate_x_range[1] - self.plate_x_range[0]) + self.plate_x_range[0]
            py = torch.rand((b,)) * (self.plate_y_range[1] - self.plate_y_range[0]) + self.plate_y_range[0]
            pz = torch.full((b,), MAT_HEIGHT)
            self.plate.set_pose(Pose.create_from_pq(torch.stack([px, py, pz], dim=-1)))

            if self._handover_reached.shape[0] != self.num_envs:
                self._handover_reached = torch.zeros(
                    (self.num_envs,), dtype=torch.bool, device=self.device
                )
            self._handover_reached[env_idx] = False

    def _get_obs_agent(self):
        qpos = concat_bimanual_state(
            self.left_agent.get_state_8d(), self.right_agent.get_state_8d()
        )
        if self.domain_randomization:
            qpos = qpos + torch.randn_like(qpos) * 0.003
        qvel = concat_bimanual_state(
            self.left_agent.robot.get_qvel()[:, self.left_agent._state_indices],
            self.right_agent.robot.get_qvel()[:, self.right_agent._state_indices],
        )
        return {"qpos": qpos, "qvel": qvel}

    def _get_obs_extra(self, info: dict) -> dict[str, Any]:
        obs = {
            "left_tcp_pose": self.left_agent.tcp_pose.raw_pose,
            "right_tcp_pose": self.right_agent.tcp_pose.raw_pose,
            "handover_reached": info["handover_reached"],
        }
        if "state" in self.obs_mode:
            obs.update(
                obj_pose=self.cube.pose.raw_pose,
                plate_pose=self.plate.pose.raw_pose,
            )
        return obs

    def evaluate(self) -> dict[str, torch.Tensor]:
        c_pos = self.cube.pose.p
        p_pos = self.plate.pose.p
        handover_xy = torch.tensor(HANDOVER_XY, dtype=torch.float32, device=self.device)
        ho_dist = torch.linalg.norm(c_pos[:, :2] - handover_xy, axis=1)
        grip_l = self.left_agent.get_gripper_opening()
        grip_r = self.right_agent.get_gripper_opening()
        self._handover_reached |= (ho_dist < 0.085) & (grip_l > 0.025)

        xy_dist = torch.linalg.norm(c_pos[:, :2] - p_pos[:, :2], axis=1)
        expected_z = MAT_HEIGHT + PLATE_BASE_HEIGHT + CUBE_HALF_SIZE
        z_err = torch.abs(c_pos[:, 2] - expected_z)
        ee_l_dist = torch.linalg.norm(self.left_agent.tcp_pos - c_pos, axis=1)
        ee_r_dist = torch.linalg.norm(self.right_agent.tcp_pos - c_pos, axis=1)

        success = (
            self._handover_reached
            & (xy_dist < self.plate_xy_tol)
            & (z_err < self.z_tol)
            & (grip_r > 0.025)
            & (ee_r_dist > self.retreat_dist)
            & (ee_l_dist > self.retreat_dist)
        )
        return {
            "success": success,
            "handover_reached": self._handover_reached.clone(),
            "xy_dist": xy_dist,
            "z_err": z_err,
            "ee_l_dist": ee_l_dist,
            "ee_r_dist": ee_r_dist,
            "grip_l": grip_l,
            "grip_r": grip_r,
        }

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict) -> torch.Tensor:
        c_pos = self.cube.pose.p
        handover_pt = torch.tensor(
            [HANDOVER_XY[0], HANDOVER_XY[1], MAT_HEIGHT + HANDOVER_PAD_HEIGHT + CUBE_HALF_SIZE],
            dtype=torch.float32,
            device=self.device,
        )
        plate_pt = self.plate.pose.p.clone()
        plate_pt[:, 2] = MAT_HEIGHT + PLATE_BASE_HEIGHT + CUBE_HALF_SIZE

        left_reach = 1.0 - torch.tanh(5.0 * torch.linalg.norm(c_pos - self.left_agent.tcp_pos, axis=1))
        to_ho = 1.0 - torch.tanh(5.0 * torch.linalg.norm(c_pos - handover_pt, axis=1))
        right_reach = 1.0 - torch.tanh(5.0 * torch.linalg.norm(c_pos - self.right_agent.tcp_pos, axis=1))
        to_plate = 1.0 - torch.tanh(5.0 * torch.linalg.norm(c_pos - plate_pt, axis=1))

        ho = info["handover_reached"].float()
        phase1 = (1.0 - ho) * (left_reach + to_ho)
        phase2 = ho * (2.0 + right_reach + to_plate)
        reward = phase1 + phase2
        reward[info["success"]] = 6.0
        return reward

    def compute_normalized_dense_reward(
        self, obs: Any, action: torch.Tensor, info: dict
    ) -> torch.Tensor:
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 6.0
