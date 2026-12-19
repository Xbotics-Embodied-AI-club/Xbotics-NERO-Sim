"""nero_sim —— NERO 七自由度机械臂的 ManiSkill3 仿真环境包（单臂与双臂）。

对外三个入口：

1. **ManiSkill3 原生批量入口**（GPU 并行 RL、批量脚本数采）：

       import gymnasium as gym
       import nero_sim

       env = gym.make("NeroPickCube-v1", num_envs=64, obs_mode="state", sim_backend="gpu")

   RL 便利构造器 `state_rl_env` / `visual_rl_env` 返回标准 `ManiSkillVectorEnv`。

2. **LeRobot 评测环境入口**（`--env.type=nero_sim`，配合 Xbotics 维护版 LeRobot）：

       lerobot-eval --env.type=nero_sim --env.task=NeroPickPlaceBin-v1 --eval.n_episodes=20

3. **LeRobot 机器人接口**（`--robot.type=nero_sim`，`lerobot-record` / `lerobot-replay`）：

       lerobot-record --robot.type=nero_sim --robot.discover_packages_path=nero_sim ...

import 本包即完成全部机器人、任务与 `NeroSim-v1` 的注册；核心不依赖 lerobot。
"""

from gymnasium.envs.registration import register

from nero_sim import envs as _envs  # noqa: F401

# 导入即向 ManiSkill3 注册 NERO 机器人与三个分发任务
from nero_sim import robots as _robots  # noqa: F401
from nero_sim.config import (
    DISTRIBUTED_TASKS,
    TASK_BIMANUAL_HANDOVER,
    TASK_INSTRUCTION,
    TASK_PICK_CUBE,
    TASK_PICK_PLACE_BIN,
)
from nero_sim.lerobot_env import NeroSimEnv
from nero_sim.wrappers import state_rl_env, visual_rl_env

register(id="NeroSim-v1", entry_point="nero_sim.lerobot_env:NeroSimEnv")

__all__ = [
    "DISTRIBUTED_TASKS",
    "TASK_BIMANUAL_HANDOVER",
    "TASK_INSTRUCTION",
    "TASK_PICK_CUBE",
    "TASK_PICK_PLACE_BIN",
    "NeroSimEnv",
    "state_rl_env",
    "visual_rl_env",
]
