"""向 ManiSkill3 注册全部三个 NERO 分发任务。

一个任务一个环境 ID，不做参数化孪生。任务默认步数统一取自 `nero_sim.config.TASK_SPECS`。
"""

from __future__ import annotations

from mani_skill.utils.registration import register_env

from nero_sim.config import (
    TASK_BIMANUAL_HANDOVER,
    TASK_PICK_CUBE,
    TASK_PICK_PLACE_BIN,
    TASK_SPECS,
)
from nero_sim.tasks.bimanual_handover import NeroBimanualHandoverEnv
from nero_sim.tasks.pick_cube import NeroPickCubeEnv
from nero_sim.tasks.pick_place_bin import NeroPickPlaceBinEnv


@register_env(
    TASK_PICK_CUBE,
    max_episode_steps=TASK_SPECS[TASK_PICK_CUBE].default_episode_length,
)
class RegisteredNeroPickCubeEnv(NeroPickCubeEnv):
    """已注册的单臂 NERO PickCube RL 基准环境。"""


@register_env(
    TASK_PICK_PLACE_BIN,
    max_episode_steps=TASK_SPECS[TASK_PICK_PLACE_BIN].default_episode_length,
)
class RegisteredNeroPickPlaceBinEnv(NeroPickPlaceBinEnv):
    """已注册的单臂 NERO 抓取入盒环境。"""


@register_env(
    TASK_BIMANUAL_HANDOVER,
    max_episode_steps=TASK_SPECS[TASK_BIMANUAL_HANDOVER].default_episode_length,
)
class RegisteredNeroBimanualHandoverEnv(NeroBimanualHandoverEnv):
    """已注册的双臂 NERO 跨区接力放盘环境。"""


__all__ = [
    "RegisteredNeroBimanualHandoverEnv",
    "RegisteredNeroPickCubeEnv",
    "RegisteredNeroPickPlaceBinEnv",
]
