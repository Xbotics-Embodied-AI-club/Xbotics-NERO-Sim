# nero_sim —— NERO 七自由度机械臂仿真环境包

基于 ManiSkill3 / SAPIEN（PhysX CPU & GPU 后端）的 NERO 七自由度机械臂（原生二指平行夹爪）仿真环境包，
覆盖单臂与双臂桌面操作任务。**独立包**：核心模块零 `lerobot` 依赖，可直接用于强化学习与批量数据生成；
接入 Xbotics 维护版 LeRobot 后同时支持 `--env.type=nero_sim` 评测口与 `--robot.type=nero_sim` 机器人接口。

## 三个分发场景

![三个 NERO 分发任务总览（3/4 视角与顶视相机）](docs/images/tasks_overview.png)

| 环境 ID | 本体 | 状态/动作维数 | 相机通道 | 说明 |
| --- | --- | --- | --- | --- |
| `NeroPickCube-v1` | 单臂 NERO | 8 维（7 臂关节 + 1 夹爪） | `top`, `wrist` | 强化学习主任务：抓取红块移至三维目标点 |
| `NeroPickPlaceBin-v1` | 单臂 NERO | 8 维（7 臂关节 + 1 夹爪） | `top`, `wrist` | 模仿学习 / VLA 主任务：抓取方块放入目标料盒 |
| `NeroBimanualHandover-v1` | 双臂 NERO（`MultiAgent`） | 16 维（左 8 + 右 8） | `top`, `wrist_left`, `wrist_right` | 双臂跨区接力放盘（左臂交接至中央垫，右臂放入陶瓷圆盘） |

本包只保留唯一一份机器人几何（`nero_sim/robots/assets/nero_gripper.urdf`），单臂与双臂共用它，关节限位全部从 URDF 现读。

### 多视角任务演示

**单臂抓取入盒（`NeroPickPlaceBin-v1`，3/4 视角 + `top` + `wrist`）**

![单臂抓取入盒多视角演示](docs/images/single_pick_place_bin.png)

**双臂跨区接力放盘（`NeroBimanualHandover-v1`，3/4 视角 + `top` + `wrist_left` + `wrist_right`）**

![双臂跨区接力放盘多视角演示](docs/images/bimanual_handover.png)

## 口径约定

- **单位**：NERO 真机与仿真统一采用 **臂关节弧度（rad）+ 夹爪开合米（m，`[0.0, 0.05]`）**。`unit_convention="real"` 与 `"maniskill"` 口径一致，非法取值直接报错。
- **动作语义**：模仿学习 / VLA 评测与录制使用绝对关节位置 `control_mode="pd_joint_pos"`；强化学习可使用默认归一化增量模式 `pd_joint_delta_pos`。
- **帧率与后端**：120 Hz 物理 / 30 Hz 控制（4 子步）；单环境评测与录制默认 `sim_backend="physx_cpu"`，批量并行 RL 默认 `sim_backend="gpu"`。

## 安装

```bash
uv add "nero_sim @ git+https://github.com/Xbotics-Embodied-AI-club/Xbotics-NERO-Sim.git"
```

安装 Xbotics 维护版 LeRobot（`xbotics-0.6`）会自动带上本包并注册 `--env.type=nero_sim`：

```bash
uv add "lerobot[training] @ git+https://github.com/Xbotics-Embodied-AI-club/lerobot.git@xbotics-0.6"
```

## 三种用法

### 1. 原生 ManiSkill3 入口（批量 RL / 脚本数采）

```python
import gymnasium as gym
import nero_sim  # import 即注册机器人与三个任务

env = gym.make("NeroPickCube-v1", num_envs=64, obs_mode="state", sim_backend="gpu")
obs, info = env.reset(seed=0)
```

RL 便利构造器返回标准 `ManiSkillVectorEnv`（双臂任务自动把字典动作展平为 16 维）：

```python
from nero_sim import state_rl_env, visual_rl_env

env = state_rl_env("NeroPickCube-v1", num_envs=256)
vis_env = visual_rl_env("NeroPickPlaceBin-v1", num_envs=64, image_size=64)
```

### 2. LeRobot 仿真评测口（`--env.type=nero_sim`）

```bash
lerobot-eval \
  --env.type=nero_sim \
  --env.task=NeroPickPlaceBin-v1 \
  --eval.n_episodes=20 \
  --policy.path=<checkpoint>
```

双臂任务同样适用，只需切换 `--env.task=NeroBimanualHandover-v1`（自动切换 16 维动作/状态与三路相机特征）。

### 3. LeRobot 机器人接口（`--robot.type=nero_sim`）

```bash
lerobot-record \
  --robot.type=nero_sim \
  --robot.task=NeroBimanualHandover-v1 \
  --robot.discover_packages_path=nero_sim \
  --teleop.type=nero_dataset_player \
  --teleop.task=NeroBimanualHandover-v1 \
  --teleop.actions_path=/path/to/planned_actions.npy \
  --teleop.discover_packages_path=nero_sim \
  ...
```

## 自检

```bash
pytest
```

- `tests/test_env_contract.py`：注册、命名空间隔离、单 URDF 与限位校验、单/双臂批量形状、RL wrapper、单位口径与动作往返。
- `tests/test_lerobot_robot.py`：LeRobot 插件发现、`connect()` 前特征完整性与单/双臂复位步进。
- `tests/test_physics_regression.py`：固定动作序列下三个环境的关节角与物体位姿回归基线。
