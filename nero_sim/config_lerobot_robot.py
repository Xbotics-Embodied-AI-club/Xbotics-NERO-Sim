"""把 NERO 仿真登记成一个 LeRobot 机器人插件（`--robot.type=nero_sim`）。

文件名必须保留 `config_` 前缀：LeRobot 的插件发现机制按配置类模块名去掉 `config_`
来定位实现模块（`config_lerobot_robot` → `lerobot_robot`）。
"""

from __future__ import annotations

from dataclasses import dataclass

from lerobot.robots import RobotConfig

from nero_sim.config import (
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_WIDTH,
    TASK_PICK_PLACE_BIN,
)


@RobotConfig.register_subclass("nero_sim")
@dataclass(kw_only=True)
class NeroSimRobotConfig(RobotConfig):
    """由 ManiSkill3 仿真扮演的 NERO（支持单臂与双臂任务）。

    Attributes:
        task: 已注册的任务 ID，决定 8 维单臂或 16 维双臂及相机通道集合。
        episode_length: 单集步数上限；为 `None` 时取任务默认上限。
        seed: 场景复位随机种子。
        observation_width: 相机宽（像素）。
        observation_height: 相机高（像素）。
        video_path: 非空时在 `disconnect()` 导出指定相机的 mp4 录像。
        video_camera: 写入录像的相机名；为 `None` 时取 `"top"`。
        state_log_path: 非空时在 `disconnect()` 保存每步关节状态与成功标志 `.npz`。
        initial_state_path: 非空时在复位后加载指定的 ManiSkill `state_dict` JSON。
        sim_backend: 物理后端，单环境录制/回放默认 `"physx_cpu"`。
    """

    task: str = TASK_PICK_PLACE_BIN
    episode_length: int | None = None
    seed: int = 0
    observation_width: int = DEFAULT_CAMERA_WIDTH
    observation_height: int = DEFAULT_CAMERA_HEIGHT
    video_path: str | None = None
    video_camera: str | None = None
    state_log_path: str | None = None
    initial_state_path: str | None = None
    sim_backend: str = "physx_cpu"
