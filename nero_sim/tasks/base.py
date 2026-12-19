"""NERO 桌面操作任务共享基类：仿真步长、灯光、相机与域随机化约定。"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.structs.types import GPUMemoryConfig, SimConfig

from nero_sim.config import (
    CONTROL_FREQ,
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_WIDTH,
    SHOWCASE_CAMERA_HEIGHT,
    SHOWCASE_CAMERA_WIDTH,
    SIM_FREQ,
)

# 腕部相机挂在 gripper_base 前下方（避开黑壳遮挡），视线直指指尖中心 (0, 0, 0.135)，
# 同时让两指在画面中呈左右对称排布。
_WRIST_MOUNT_POSE = sapien_utils.look_at(
    eye=[0.075, 0.0, 0.045], target=[0.0, 0.0, 0.145], up=[1.0, 0.0, 0.0]
)


def make_wrist_camera_config(
    name: str,
    mount_link: Any,
    width: int = DEFAULT_CAMERA_WIDTH,
    height: int = DEFAULT_CAMERA_HEIGHT,
) -> CameraConfig:
    """构造挂在 `gripper_base` 上的腕部相机配置。"""
    return CameraConfig(
        name,
        pose=_WRIST_MOUNT_POSE,
        width=width,
        height=height,
        fov=np.deg2rad(65.0),
        near=0.015,
        far=5.0,
        mount=mount_link,
    )


def make_top_camera_config(
    eye: list[float],
    target: list[float],
    width: int = DEFAULT_CAMERA_WIDTH,
    height: int = DEFAULT_CAMERA_HEIGHT,
    fov_deg: float = 55.0,
) -> CameraConfig:
    """构造固定俯视全局相机配置。"""
    pose = sapien_utils.look_at(eye=eye, target=target)
    return CameraConfig(
        "top",
        pose=pose,
        width=width,
        height=height,
        fov=np.deg2rad(fov_deg),
        near=0.05,
        far=8.0,
    )


def sample_yaw_quaternions(
    n: int, yaw_lo: float, yaw_hi: float, device: torch.device
) -> torch.Tensor:
    """生成 `(n, 4)` 绕 Z 轴随机偏航的四元数（wxyz）。"""
    yaw = torch.rand((n,), device=device) * (yaw_hi - yaw_lo) + yaw_lo
    q = torch.zeros((n, 4), device=device, dtype=torch.float32)
    q[:, 0] = torch.cos(yaw / 2.0)
    q[:, 3] = torch.sin(yaw / 2.0)
    return q


class NeroTabletopBaseEnv(BaseEnv):
    """NERO 桌面操作任务共享基类（120 Hz 物理 / 30 Hz 控制）。"""

    def __init__(
        self,
        *args,
        domain_randomization: bool = False,
        robot_init_qpos_noise: float = 0.0,
        **kwargs,
    ):
        self.domain_randomization = bool(domain_randomization)
        self.robot_init_qpos_noise = float(robot_init_qpos_noise)
        super().__init__(*args, **kwargs)

    @property
    def _default_sim_config(self) -> SimConfig:
        return SimConfig(
            sim_freq=SIM_FREQ,
            control_freq=CONTROL_FREQ,
            gpu_memory_config=GPUMemoryConfig(
                found_lost_pairs_capacity=2**25,
                max_rigid_patch_count=2**19,
                max_rigid_contact_count=2**21,
            ),
        )

    @property
    def _default_human_render_camera_configs(self) -> CameraConfig:
        pose = sapien_utils.look_at(eye=[1.15, 0.42, 0.66], target=[0.36, 0.0, 0.10])
        return CameraConfig(
            "render_camera",
            pose=pose,
            width=SHOWCASE_CAMERA_WIDTH,
            height=SHOWCASE_CAMERA_HEIGHT,
            fov=np.deg2rad(50.0),
            near=0.05,
            far=8.0,
        )

    def _setup_lighting(self):
        self.scene.set_ambient_light([0.54, 0.55, 0.58])
        self.scene.add_directional_light([0.3, -0.2, -1.0], [1.25, 1.23, 1.20], shadow=True)
        self.scene.add_directional_light([-0.6, 0.35, -0.7], [0.65, 0.67, 0.72], shadow=False)
