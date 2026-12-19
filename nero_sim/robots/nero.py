"""NERO 七自由度机械臂 + 原生平行二指夹爪的 ManiSkill3 Agent。

本包只保留唯一一份 URDF（`assets/nero_gripper.urdf`），单臂任务与双臂任务共用它。
关节限位一律从该 URDF 现读，避免手抄常量与物理模型漂移。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import sapien
import torch
from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.controllers import (
    PDJointPosControllerConfig,
    PDJointPosMimicControllerConfig,
)
from mani_skill.agents.registration import register_agent
from mani_skill.utils import common
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.pose import Pose

from nero_sim.config import (
    ARM_JOINT_NAMES,
    DEFAULT_ARM_QPOS,
    EE_TCP_LOCAL_OFFSET,
    GRIPPER_CLOSE,
    GRIPPER_JOINT_NAMES,
    GRIPPER_OPEN,
)

NERO_URDF_PATH = str(Path(__file__).resolve().parent / "assets" / "nero_gripper.urdf")


def read_joint_limits() -> dict[str, tuple[float, float]]:
    """从包内唯一 URDF 现读全部非固定关节的 `(lower, upper)` 限位。"""
    root = ET.parse(NERO_URDF_PATH).getroot()
    limits: dict[str, tuple[float, float]] = {}
    for joint in root.iter("joint"):
        if joint.get("type") == "fixed":
            continue
        limit = joint.find("limit")
        if limit is not None:
            limits[joint.attrib["name"]] = (
                float(limit.attrib["lower"]),
                float(limit.attrib["upper"]),
            )
    return limits


def gripper_limit_m() -> tuple[float, float]:
    """返回主控夹爪关节 `gripper_joint1` 的物理行程限位（米）。"""
    limits = read_joint_limits()
    if "gripper_joint1" not in limits:
        raise ValueError(f"{NERO_URDF_PATH} 缺少 gripper_joint1 限位定义")
    return limits["gripper_joint1"]


@register_agent()
class NERO(BaseAgent):
    """NERO 七自由度机械臂（原生二指平行夹爪）ManiSkill3 Agent。

    动作空间为 8 维：`[joint1..joint7, gripper]`，其中 `gripper` 控制 `gripper_joint1`
    （米，范围 `[0.0, 0.05]`），`gripper_joint2` 通过 mimic 控制器同步反向运动。
    """

    uid = "nero"
    urdf_path = NERO_URDF_PATH
    disable_self_collisions = True
    urdf_config: ClassVar[dict[str, Any]] = {
        "_materials": {
            "gripper": {"static_friction": 2.0, "dynamic_friction": 2.0, "restitution": 0.0}
        },
        "link": {
            "gripper_link1": {
                "material": "gripper", "patch_radius": 0.1, "min_patch_radius": 0.1
            },
            "gripper_link2": {
                "material": "gripper", "patch_radius": 0.1, "min_patch_radius": 0.1
            },
        },
    }

    arm_joint_names: ClassVar[list[str]] = list(ARM_JOINT_NAMES)
    gripper_joint_names: ClassVar[list[str]] = list(GRIPPER_JOINT_NAMES)

    arm_stiffness: ClassVar[list[float]] = [240.0, 200.0, 160.0, 120.0, 80.0, 40.0, 25.0]
    arm_damping: ClassVar[list[float]] = [40.0, 35.0, 30.0, 22.0, 15.0, 8.0, 5.0]
    arm_force_limit: ClassVar[list[float]] = [40.0] * 7

    gripper_stiffness = 800.0
    gripper_damping = 30.0
    gripper_force_limit = 45.0

    keyframes: ClassVar[dict[str, Keyframe]] = {
        "rest": Keyframe(
            qpos=np.array(
                [*DEFAULT_ARM_QPOS, GRIPPER_OPEN, -GRIPPER_OPEN], dtype=np.float64
            ),
            pose=sapien.Pose(),
        ),
    }

    def __init__(self, *args, **kwargs):
        self._ee_local_pose = sapien.Pose(p=list(EE_TCP_LOCAL_OFFSET))
        super().__init__(*args, **kwargs)

    @property
    def _controller_configs(self):
        grip_lo, grip_hi = gripper_limit_m()
        mimic_cfg = {
            "gripper_joint2": {
                "joint": "gripper_joint1",
                "multiplier": -1.0,
                "offset": 0.0,
            }
        }

        arm_pd_joint_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            lower=None,
            upper=None,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            normalize_action=False,
        )
        arm_pd_joint_delta_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            lower=-0.1,
            upper=0.1,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            use_delta=True,
            normalize_action=True,
        )
        arm_pd_joint_target_delta_pos = deepcopy(arm_pd_joint_delta_pos)
        arm_pd_joint_target_delta_pos.use_target = True

        # 绝对位置模式（模仿学习 / VLA / 专家回放）：夹爪直接接收米制开合目标 [0.0, 0.05]。
        gripper_pd_joint_pos = PDJointPosMimicControllerConfig(
            self.gripper_joint_names,
            lower=grip_lo,
            upper=grip_hi,
            stiffness=self.gripper_stiffness,
            damping=self.gripper_damping,
            force_limit=self.gripper_force_limit,
            normalize_action=False,
            mimic=mimic_cfg,
        )
        # 归一化模式（强化学习）：动作 [-1, 1] 线性映射到夹爪真实物理行程 [grip_lo, grip_hi]。
        gripper_pd_joint_pos_norm = PDJointPosMimicControllerConfig(
            self.gripper_joint_names,
            lower=grip_lo,
            upper=grip_hi,
            stiffness=self.gripper_stiffness,
            damping=self.gripper_damping,
            force_limit=self.gripper_force_limit,
            normalize_action=True,
            mimic=mimic_cfg,
        )

        return {
            "pd_joint_delta_pos": {
                "arm": arm_pd_joint_delta_pos,
                "gripper": gripper_pd_joint_pos_norm,
                "balance_passive_force": True,
            },
            "pd_joint_target_delta_pos": {
                "arm": arm_pd_joint_target_delta_pos,
                "gripper": gripper_pd_joint_pos_norm,
                "balance_passive_force": True,
            },
            "pd_joint_pos": {
                "arm": arm_pd_joint_pos,
                "gripper": gripper_pd_joint_pos,
                "balance_passive_force": True,
            },
        }

    def _after_init(self):
        # SAPIEN 3 通过 loader.parse() 构建关节树时不会自动下发 disable_self_collisions，
        # 相邻凸包 STL（link5/link6/link7/gripper_flange）会产生自碰撞排斥力；
        # 给本体所有 link 置位 group 2 的同一自碰撞忽略位（不阻碍与桌面/物体/另一臂碰撞）。
        bit_idx = 30 if self._agent_idx is None else 29 - int(self._agent_idx)
        for link in self.robot.get_links():
            link.set_collision_group_bit(group=2, bit_idx=bit_idx, bit=1)

        self.gripper_base_link = self.robot.links_map["gripper_base"]
        self.finger1_link = self.robot.links_map["gripper_link1"]
        self.finger2_link = self.robot.links_map["gripper_link2"]
        self._arm_joint_indices = [
            self.robot.active_joints_map[n].active_index[0].item()
            for n in self.arm_joint_names
        ]
        self._gripper_joint1_index = (
            self.robot.active_joints_map["gripper_joint1"].active_index[0].item()
        )
        self._state_indices = torch.tensor(
            [*self._arm_joint_indices, self._gripper_joint1_index],
            dtype=torch.long,
            device=self.device,
        )

    def get_state_8d(self) -> torch.Tensor:
        """返回 `(num_envs, 8)` 的标准状态 `[joint1..joint7, gripper_joint1]`（rad / m）。"""
        return self.robot.get_qpos()[:, self._state_indices]

    def get_gripper_opening(self) -> torch.Tensor:
        """返回 `(num_envs,)` 的主控夹爪开口（米，范围 `[0.0, 0.05]`）。"""
        return self.robot.get_qpos()[:, self._gripper_joint1_index]

    @property
    def tcp_pose(self) -> Pose:
        """末端抓握中心（TCP）在世界系下的位姿，供奖励、成功判定与 IK 统一引用。"""
        return self.gripper_base_link.pose * self._ee_local_pose

    @property
    def tcp_pos(self) -> torch.Tensor:
        return self.tcp_pose.p

    def is_grasping(
        self, obj: Actor, min_force: float = 0.5, max_angle: float = 85.0
    ) -> torch.Tensor:
        """以两指接触力方向夹角判别机械臂是否真正夹住目标刚体。"""
        l_force = self.scene.get_pairwise_contact_forces(self.finger1_link, obj)
        r_force = self.scene.get_pairwise_contact_forces(self.finger2_link, obj)
        l_mag = torch.linalg.norm(l_force, axis=1)
        r_mag = torch.linalg.norm(r_force, axis=1)

        # 两个指节在各自局部系下「张开」方向均为 +Z：
        # gripper_joint1(axis=+Z, open=+0.05) → 局部 +Z；
        # gripper_joint2(axis=-Z, open=-0.05，已绕基座 Z 转 180°) → (-0.05)*(-Z) = 局部 +Z。
        # get_pairwise_contact_forces(finger, obj) 返回物体对指节的反作用力（指向张开方向）。
        l_dir = self.finger1_link.pose.to_transformation_matrix()[..., :3, 2]
        r_dir = self.finger2_link.pose.to_transformation_matrix()[..., :3, 2]
        l_angle = common.compute_angle_between(l_dir, l_force)
        r_angle = common.compute_angle_between(r_dir, r_force)

        l_contact = (l_mag >= min_force) & (torch.rad2deg(l_angle) <= max_angle)
        r_contact = (r_mag >= min_force) & (torch.rad2deg(r_angle) <= max_angle)
        return l_contact & r_contact

    def is_static(self, threshold: float = 0.2) -> torch.Tensor:
        """7 个臂关节最大角速度不超过 `threshold`（rad/s）即视为静止。"""
        qvel = self.robot.get_qvel()[:, self._arm_joint_indices]
        return torch.max(torch.abs(qvel), dim=1)[0] <= threshold

    def reset(self, init_qpos: torch.Tensor | None = None):
        super().reset(init_qpos=init_qpos)


__all__ = ["GRIPPER_CLOSE", "GRIPPER_OPEN", "NERO", "NERO_URDF_PATH", "gripper_limit_m", "read_joint_limits"]
