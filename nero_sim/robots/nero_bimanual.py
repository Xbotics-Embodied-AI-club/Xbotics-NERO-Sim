"""双臂 NERO（MultiAgent）的统一打包与拆包约定。

双臂环境通过 ManiSkill3 的 `robot_uids=("nero", "nero")` 自动组合两台 `NERO` Agent，
共用同一份 URDF 与控制器定义；本模块只定义 16 维向量与 `MultiAgent` 字典之间的唯一映射。
"""

from __future__ import annotations

import numpy as np
import torch

from nero_sim.robots.nero import NERO

BIMANUAL_ROBOT_UIDS: tuple[str, str] = (NERO.uid, NERO.uid)
LEFT_AGENT_KEY = f"{NERO.uid}-0"
RIGHT_AGENT_KEY = f"{NERO.uid}-1"


def split_bimanual_action(action_16d: np.ndarray | torch.Tensor) -> dict[str, np.ndarray | torch.Tensor]:
    """把 `(..., 16)` 双臂动作拆成 `MultiAgent` 约定的左右臂字典。"""
    if action_16d.shape[-1] != 16:
        raise ValueError(f"双臂动作最后一维必须是 16，收到 {action_16d.shape}")
    return {
        LEFT_AGENT_KEY: action_16d[..., :8],
        RIGHT_AGENT_KEY: action_16d[..., 8:16],
    }


def concat_bimanual_state(left_8d: torch.Tensor, right_8d: torch.Tensor) -> torch.Tensor:
    """把左右臂各自 `(N, 8)` 状态拼成 `(N, 16)` 标准双臂状态。"""
    return torch.cat([left_8d, right_8d], dim=-1)
