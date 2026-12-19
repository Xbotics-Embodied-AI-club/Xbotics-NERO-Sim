"""NERO 仿真包的唯一配置真相源。

关节顺序、动作/状态维数、相机通道与分辨率、自然语言指令以及工作空间尺寸全部在此声明，
任务环境、LeRobot 评测口、LeRobot 机器人接口与回放遥操器统一引用本模块，不另抄第二份。
"""

from __future__ import annotations

from dataclasses import dataclass

# ── 关节与状态/动作命名（与 NERO 真机及 LeRobot 数据集同序） ───────────────────
ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"joint{i}" for i in range(1, 8))
GRIPPER_JOINT_NAMES: tuple[str, ...] = ("gripper_joint1", "gripper_joint2")
SINGLE_STATE_JOINT_NAMES: tuple[str, ...] = (*ARM_JOINT_NAMES, "gripper")
BIMANUAL_STATE_JOINT_NAMES: tuple[str, ...] = (
    *(f"left_{n}" for n in SINGLE_STATE_JOINT_NAMES),
    *(f"right_{n}" for n in SINGLE_STATE_JOINT_NAMES),
)

# ── 机器人默认姿态与夹爪行程（弧度 / 米） ────────────────────────────────────────
DEFAULT_ARM_QPOS: tuple[float, ...] = (0.0, 0.0, 0.0, 1.22, 0.0, 0.0, 1.31)
GRIPPER_OPEN: float = 0.05
GRIPPER_CLOSE: float = 0.0
# gripper_base 局部系下的末端抓握中心（TCP）偏移（米）；指尖网格范围 z∈[0.0593, 0.1358]，0.125 对齐指垫中心。
EE_TCP_LOCAL_OFFSET: tuple[float, float, float] = (0.0, 0.0, 0.125)

# ── 仿真频率与控制频率 ──────────────────────────────────────────────────────────
SIM_FREQ: int = 120
CONTROL_FREQ: int = 30

# ── 场景几何尺寸（米） ──────────────────────────────────────────────────────────
TABLE_TOP_Z: float = 0.0
TABLE_THICKNESS: float = 0.05
MAT_HEIGHT: float = 0.002
CUBE_SIZE: float = 0.044
CUBE_HALF_SIZE: float = CUBE_SIZE / 2.0

# 单臂「抓取入盒」料盒尺寸（内净空宽敞，适配 44 mm 方块）
BIN_OUTER_SIZE: tuple[float, float, float] = (0.16, 0.16, 0.055)
BIN_WALL_THICKNESS: float = 0.008
BIN_BOTTOM_THICKNESS: float = 0.008

# 双臂跨区接力放盘几何
LEFT_BASE_Y: float = 0.26
RIGHT_BASE_Y: float = -0.26
HANDOVER_XY: tuple[float, float] = (0.40, 0.0)
HANDOVER_PAD_RADIUS: float = 0.062
HANDOVER_PAD_HEIGHT: float = 0.002
PLATE_RADIUS: float = 0.090
PLATE_BASE_HEIGHT: float = 0.008
PLATE_RIM_HEIGHT: float = 0.020
PLATE_RIM_THICKNESS: float = 0.011
PLATE_RIM_SEGMENTS: int = 18

# ── 默认相机分辨率与通道 ────────────────────────────────────────────────────────
SINGLE_CAMERA_NAMES: tuple[str, ...] = ("top", "wrist")
BIMANUAL_CAMERA_NAMES: tuple[str, ...] = ("top", "wrist_left", "wrist_right")
DEFAULT_CAMERA_WIDTH: int = 320
DEFAULT_CAMERA_HEIGHT: int = 240
SHOWCASE_CAMERA_WIDTH: int = 640
SHOWCASE_CAMERA_HEIGHT: int = 480

# ── 已注册任务目录与自然语言指令（唯一声明处） ───────────────────────────────────
TASK_PICK_CUBE = "NeroPickCube-v1"
TASK_PICK_PLACE_BIN = "NeroPickPlaceBin-v1"
TASK_BIMANUAL_HANDOVER = "NeroBimanualHandover-v1"

DISTRIBUTED_TASKS: tuple[str, ...] = (
    TASK_PICK_CUBE,
    TASK_PICK_PLACE_BIN,
    TASK_BIMANUAL_HANDOVER,
)


@dataclass(frozen=True)
class TaskSpec:
    """每个分发任务的静态契约，供 LeRobot 插件在创建仿真之前读取特征形状。"""

    task_id: str
    is_bimanual: bool
    joint_names: tuple[str, ...]
    camera_names: tuple[str, ...]
    default_instruction: str
    default_episode_length: int
    robot_type: str


TASK_SPECS: dict[str, TaskSpec] = {
    TASK_PICK_CUBE: TaskSpec(
        task_id=TASK_PICK_CUBE,
        is_bimanual=False,
        joint_names=SINGLE_STATE_JOINT_NAMES,
        camera_names=SINGLE_CAMERA_NAMES,
        default_instruction="Pick up the red cube and lift it to the target position.",
        default_episode_length=200,
        robot_type="nero_follower",
    ),
    TASK_PICK_PLACE_BIN: TaskSpec(
        task_id=TASK_PICK_PLACE_BIN,
        is_bimanual=False,
        joint_names=SINGLE_STATE_JOINT_NAMES,
        camera_names=SINGLE_CAMERA_NAMES,
        default_instruction="Pick up the red cube and place it into the bin.",
        default_episode_length=300,
        robot_type="nero_follower",
    ),
    TASK_BIMANUAL_HANDOVER: TaskSpec(
        task_id=TASK_BIMANUAL_HANDOVER,
        is_bimanual=True,
        joint_names=BIMANUAL_STATE_JOINT_NAMES,
        camera_names=BIMANUAL_CAMERA_NAMES,
        default_instruction=(
            "Left arm picks the red cube and hands it over to the central pad, "
            "then the right arm picks it up and places it into the ceramic plate."
        ),
        default_episode_length=420,
        robot_type="bi_nero_follower",
    ),
}

TASK_INSTRUCTION: dict[str, str] = {
    task_id: spec.default_instruction for task_id, spec in TASK_SPECS.items()
}


def get_task_spec(task_id: str) -> TaskSpec:
    """按已注册环境 ID 返回其静态契约；未知 ID 立即抛错。"""
    if task_id not in TASK_SPECS:
        raise ValueError(
            f"未知任务 {task_id!r}；可用任务：{sorted(TASK_SPECS)}"
        )
    return TASK_SPECS[task_id]
