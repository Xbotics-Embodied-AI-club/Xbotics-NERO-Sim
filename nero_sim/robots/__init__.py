"""NERO 单臂与双臂机器人 Agent 注册。"""

from nero_sim.robots import nero as _nero  # noqa: F401
from nero_sim.robots.nero import NERO, NERO_URDF_PATH, gripper_limit_m, read_joint_limits
from nero_sim.robots.nero_bimanual import (
    BIMANUAL_ROBOT_UIDS,
    LEFT_AGENT_KEY,
    RIGHT_AGENT_KEY,
    concat_bimanual_state,
    split_bimanual_action,
)

__all__ = [
    "BIMANUAL_ROBOT_UIDS",
    "LEFT_AGENT_KEY",
    "NERO",
    "NERO_URDF_PATH",
    "RIGHT_AGENT_KEY",
    "concat_bimanual_state",
    "gripper_limit_m",
    "read_joint_limits",
    "split_bimanual_action",
]
