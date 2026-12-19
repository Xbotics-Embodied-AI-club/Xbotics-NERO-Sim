"""由 ManiSkill3 仿真扮演的 NERO 机器人，实现 LeRobot `Robot` 接口。

内部复用 `NeroSimEnv`（`auto_reset=False`），保证 `lerobot-record`、`lerobot-replay`
与 `lerobot-eval` 走同一套底层仿真与口径，不存在第二套驱动。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from lerobot.robots import Robot

try:
    from lerobot.lerobot_types import RobotAction, RobotObservation
except ImportError:
    from lerobot.types import RobotAction, RobotObservation

from nero_sim.config import get_task_spec
from nero_sim.config_lerobot_robot import NeroSimRobotConfig
from nero_sim.lerobot_env import NeroSimEnv

CONTROL_MODE = "pd_joint_pos"


def _restore_state_dict(env: NeroSimEnv, state_path: str) -> None:
    """从 JSON 还原 ManiSkill 场景状态，用于与离线规划轨迹同初态回放。"""
    payload = json.loads(Path(state_path).read_text())
    device = env._env.unwrapped.device

    def _to_tensor(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _to_tensor(v) for k, v in obj.items()}
        return torch.as_tensor(obj, dtype=torch.float32, device=device)

    env._env.unwrapped.set_state_dict(_to_tensor(payload))


class NeroSimRobot(Robot):
    """由仿真扮演的 NERO 机械臂，支持单臂 8 维与双臂 16 维任务。"""

    config_class = NeroSimRobotConfig
    name = "nero_follower"

    def __init__(self, config: NeroSimRobotConfig):
        super().__init__(config)
        self.config = config
        self._spec = get_task_spec(config.task)
        self.name = self._spec.robot_type
        self._env: NeroSimEnv | None = None
        self._obs: dict[str, Any] | None = None
        self._frames: list[np.ndarray] = []
        self._states: list[np.ndarray] = []
        self._success: list[bool] = []
        self.last_info: dict[str, Any] = {}

    @property
    def _joint_names(self) -> tuple[str, ...]:
        return self._spec.joint_names

    @property
    def _camera_names(self) -> tuple[str, ...]:
        return self._spec.camera_names

    @property
    def observation_features(self) -> dict[str, Any]:
        """在 `connect()` 之前即可返回完整的关节与多相机特征声明。"""
        feats: dict[str, Any] = {f"{name}.pos": float for name in self._joint_names}
        shape = (self.config.observation_height, self.config.observation_width, 3)
        for cam in self._camera_names:
            feats[cam] = shape
        return feats

    @property
    def action_features(self) -> dict[str, Any]:
        return {f"{name}.pos": float for name in self._joint_names}

    @property
    def is_connected(self) -> bool:
        return self._env is not None

    @property
    def is_calibrated(self) -> bool:
        return True

    @property
    def task_description(self) -> str:
        if self._env is not None:
            return self._env.task_description
        return self._spec.default_instruction

    def connect(self, calibrate: bool = True) -> None:
        if self._env is not None:
            return
        self._env = NeroSimEnv(
            task=self.config.task,
            obs_type="pixels_agent_pos",
            obs_mode="rgb",
            render_mode="rgb_array",
            observation_width=self.config.observation_width,
            observation_height=self.config.observation_height,
            episode_length=self.config.episode_length,
            num_envs=1,
            control_mode=CONTROL_MODE,
            unit_convention="real",
            auto_reset=False,
            sim_backend=self.config.sim_backend,
        )
        self.reset(seed=self.config.seed)

    def reset(self, seed: int | None = None) -> None:
        """重置仿真回合；若配置了 `initial_state_path` 则恢复该初态。"""
        if self._env is None:
            raise RuntimeError("请先调用 connect() 再 reset()")
        use_seed = self.config.seed if seed is None else seed
        obs, _ = self._env.reset(seed=use_seed)
        if self.config.initial_state_path is not None:
            _restore_state_dict(self._env, self.config.initial_state_path)
            raw_obs = self._env._env.unwrapped.get_obs()
            obs = self._env._format_raw_obs(raw_obs)
        self._obs = obs
        self.last_info = {}

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def get_observation(self) -> RobotObservation:
        if self._env is None or self._obs is None:
            raise RuntimeError("请先调用 connect() 再读取观测")
        agent_pos = np.asarray(self._obs["agent_pos"], dtype=np.float32).reshape(-1)
        out: dict[str, Any] = {
            f"{name}.pos": float(agent_pos[i]) for i, name in enumerate(self._joint_names)
        }
        for cam in self._camera_names:
            out[cam] = self._obs["pixels"][cam]
        return out

    def send_action(self, action: RobotAction) -> RobotAction:
        if self._env is None:
            raise RuntimeError("请先调用 connect() 再下发动作")
        missing = [f"{n}.pos" for n in self._joint_names if f"{n}.pos" not in action]
        if missing:
            raise KeyError(f"动作字典缺少关节键：{missing}")

        vec = np.array(
            [float(action[f"{name}.pos"]) for name in self._joint_names],
            dtype=np.float32,
        )
        obs, _reward, _terminated, _truncated, info = self._env.step(vec)
        self._obs = obs
        self.last_info = dict(info)

        if self.config.video_path is not None:
            cam = self.config.video_camera or "top"
            self._frames.append(obs["pixels"][cam].copy())
        if self.config.state_log_path is not None:
            self._states.append(np.asarray(obs["agent_pos"], dtype=np.float32).copy())
            self._success.append(bool(info.get("is_success", False)))

        return {f"{name}.pos": float(vec[i]) for i, name in enumerate(self._joint_names)}

    def disconnect(self) -> None:
        if self.config.video_path is not None and self._frames:
            out_path = Path(self.config.video_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            h, w = self._frames[0].shape[:2]
            writer = cv2.VideoWriter(
                str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h)
            )
            for frame in self._frames:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            writer.release()
        if self.config.state_log_path is not None and self._states:
            out_npz = Path(self.config.state_log_path)
            out_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                out_npz,
                state=np.stack(self._states, axis=0),
                success=np.asarray(self._success, dtype=bool),
            )
        if self._env is not None:
            self._env.close()
            self._env = None
        self._obs = None
        self._frames = []
        self._states = []
        self._success = []
        self.last_info = {}
