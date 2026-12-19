"""把「回放离线规划轨迹或已有数据集」登记为 LeRobot 遥操器插件。

文件名保留 `config_` 前缀以匹配 LeRobot 插件发现约定（`config_lerobot_teleoperator`
→ `lerobot_teleoperator`）。
"""

from __future__ import annotations

from dataclasses import dataclass

from lerobot.teleoperators.config import TeleoperatorConfig

from nero_sim.config import TASK_PICK_PLACE_BIN


@TeleoperatorConfig.register_subclass("nero_dataset_player")
@dataclass(kw_only=True)
class NeroDatasetPlayerConfig(TeleoperatorConfig):
    """播一串已经规划好或已录制的 NERO 动作序列（`repo_id` 与 `actions_path` 二选一）。

    Attributes:
        task: 目标任务 ID，决定 8 维单臂或 16 维双臂关节名列表。
        repo_id: 源 LeRobot 数据集 ID（与 `actions_path` 互斥）。
        episode: 回放数据集时的回合编号。
        root: 源数据集本地根目录，为 `None` 时走默认缓存。
        actions_path: 离线规划 `.npy` 路径，形状 `(T, 8)` 或 `(T, 16)`（与 `repo_id` 互斥）。
    """

    task: str = TASK_PICK_PLACE_BIN
    repo_id: str | None = None
    episode: int | None = None
    root: str | None = None
    actions_path: str | None = None
