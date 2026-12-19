"""播放型遥操器：把离线规划的 `.npy` 或已有 LeRobot 数据集逐帧喂给 `lerobot-record`。

按关节名对齐通道、不做隐式单位换算，保证仿真录出的数据与真机录出的数据走同一条
`lerobot-record` 产线。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.teleoperators.teleoperator import Teleoperator

try:
    from lerobot.lerobot_types import RobotAction
except ImportError:
    from lerobot.types import RobotAction

from nero_sim.config import get_task_spec
from nero_sim.config_lerobot_teleoperator import NeroDatasetPlayerConfig


class NeroDatasetPlayer(Teleoperator):
    """将离线动作序列或已录数据集作为遥操输入回放给 `lerobot-record`。"""

    config_class = NeroDatasetPlayerConfig
    name = "nero_dataset_player"

    def __init__(self, config: NeroDatasetPlayerConfig):
        super().__init__(config)
        self.config = config
        self._spec = get_task_spec(config.task)
        self._actions: np.ndarray | None = None
        self._cursor = 0

    @property
    def _joint_names(self) -> tuple[str, ...]:
        return self._spec.joint_names

    @property
    def action_features(self) -> dict[str, Any]:
        return {f"{name}.pos": float for name in self._joint_names}

    @property
    def feedback_features(self) -> dict[str, Any]:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._actions is not None

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        from_dataset = self.config.repo_id is not None
        from_file = self.config.actions_path is not None
        if from_dataset == from_file:
            raise ValueError(
                "`repo_id` 与 `actions_path` 必须恰好给一个："
                f"repo_id={self.config.repo_id!r}, actions_path={self.config.actions_path!r}"
            )
        want_dim = len(self._joint_names)
        if from_file:
            actions = np.load(self.config.actions_path)
            if actions.ndim != 2 or actions.shape[1] != want_dim:
                raise ValueError(
                    f"{self.config.actions_path} 形状是 {actions.shape}，"
                    f"任务 {self.config.task} 需要 (帧数, {want_dim})。"
                )
            self._actions = np.asarray(actions, dtype=np.float64)
            self._cursor = 0
            return

        if self.config.episode is None:
            raise ValueError("从数据集回放时必须指定 `episode`")
        dataset = LeRobotDataset(
            self.config.repo_id, root=self.config.root, episodes=[self.config.episode]
        )
        names = dataset.features["action"]["names"]
        want_names = [f"{n}.pos" for n in self._joint_names]
        if sorted(names) != sorted(want_names):
            raise ValueError(
                f"源数据集关节名与任务 {self.config.task} 不一致：\n"
                f"  源：{names}\n  期望：{want_names}"
            )
        order = [names.index(n) for n in want_names]
        column = dataset.select_columns("action")
        self._actions = np.asarray(
            [column[i]["action"] for i in range(dataset.num_frames)], dtype=np.float64
        )[:, order]
        self._cursor = 0

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def get_action(self) -> RobotAction:
        if self._actions is None:
            raise RuntimeError("请先调用 connect() 再读取回放动作")
        row = self._actions[min(self._cursor, len(self._actions) - 1)]
        self._cursor += 1
        return {f"{name}.pos": float(row[i]) for i, name in enumerate(self._joint_names)}

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        pass

    def disconnect(self) -> None:
        self._actions = None
        self._cursor = 0

    @property
    def n_frames(self) -> int:
        if self._actions is None:
            raise RuntimeError("请先调用 connect() 再查询帧数")
        return len(self._actions)
