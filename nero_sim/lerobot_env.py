"""把 ManiSkill3 NERO 任务（单臂与双臂）包装成 LeRobot 评测用的单环境 `gym.Env`。

对外观测格式遵循 LeRobot 约定：`{"pixels": {相机名: (H, W, 3) uint8}, "agent_pos": (D,) float32}`。
单臂任务（`NeroPickCube-v1` / `NeroPickPlaceBin-v1`）输出 8 维状态与 `top`/`wrist` 两路相机；
双臂任务（`NeroBimanualHandover-v1`）输出 16 维状态与 `top`/`wrist_left`/`wrist_right` 三路相机。
"""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from nero_sim._core import _make_maniskill
from nero_sim.config import (
    TASK_INSTRUCTION,
    TASK_PICK_PLACE_BIN,
    get_task_spec,
)
from nero_sim.robots.nero_bimanual import (
    LEFT_AGENT_KEY,
    RIGHT_AGENT_KEY,
    split_bimanual_action,
)


def _to_numpy(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


class NeroSimEnv(gym.Env):
    """NERO 仿真场景的单环境视图，供 `lerobot-eval` 与 `NeroSimRobot` 共享。

    Attributes:
        task: 底层 ManiSkill3 环境 ID。
        task_description: 喂给 VLA / 策略的自然语言任务指令。
        obs_type: `"pixels"` 或 `"pixels_agent_pos"`。
        observation_width: 生效相机宽度。
        observation_height: 生效相机高度。
        unit_convention: `"real"` 或 `"maniskill"`（NERO 真机与仿真统一采用 rad + m）。
    """

    metadata: ClassVar[dict] = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        task: str = TASK_PICK_PLACE_BIN,
        task_description: str | None = None,
        obs_type: str = "pixels_agent_pos",
        obs_mode: str = "rgb",
        render_mode: str = "rgb_array",
        observation_width: int | None = None,
        observation_height: int | None = None,
        episode_length: int | None = None,
        num_envs: int = 1,
        control_mode: str | None = "pd_joint_pos",
        unit_convention: str = "real",
        auto_reset: bool = True,
        sim_backend: str = "physx_cpu",
        sim_config: dict | None = None,
        **kwargs,
    ):
        super().__init__()
        self._spec = get_task_spec(task)
        self.task = task
        if task_description is None:
            task_description = TASK_INSTRUCTION[task]
        self.task_description = task_description
        self.obs_type = obs_type
        self.render_mode = render_mode
        self.num_envs = num_envs
        if unit_convention not in ("real", "maniskill"):
            raise ValueError(
                f"unit_convention 只能是 'real' 或 'maniskill'，收到 {unit_convention!r}"
            )
        self.unit_convention = unit_convention
        self.auto_reset = auto_reset
        if (observation_width is None) != (observation_height is None):
            raise ValueError(
                "observation_width 与 observation_height 必须同时给或同时不给。"
            )
        resolved_ep_len = (
            self._spec.default_episode_length if episode_length is None else int(episode_length)
        )
        self._max_episode_steps = resolved_ep_len
        if kwargs:
            print(f"NeroSimEnv 忽略了这些参数：{sorted(kwargs)}")

        self._env = _make_maniskill(
            task,
            num_envs=num_envs,
            obs_mode=obs_mode,
            sensor_width=observation_width,
            sensor_height=observation_height,
            render_mode=render_mode,
            control_mode=control_mode,
            max_episode_steps=resolved_ep_len,
            sim_backend=sim_backend,
            sim_config=sim_config,
        )

        sensor_configs = self._env.unwrapped._sensor_configs
        self._camera_names = list(self._spec.camera_names)
        missing_cams = [c for c in self._camera_names if c not in sensor_configs]
        if missing_cams:
            raise ValueError(f"环境 {task} 缺少预期相机：{missing_cams}")

        first = sensor_configs[self._camera_names[0]]
        self.observation_height = int(first.height)
        self.observation_width = int(first.width)
        for name in self._camera_names[1:]:
            cfg = sensor_configs[name]
            if (int(cfg.height), int(cfg.width)) != (
                self.observation_height,
                self.observation_width,
            ):
                raise ValueError(
                    f"相机 {name} 尺寸 {cfg.width}×{cfg.height} 与 "
                    f"{self._camera_names[0]} 不一致。"
                )

        image_space = spaces.Box(
            low=0,
            high=255,
            shape=(self.observation_height, self.observation_width, 3),
            dtype=np.uint8,
        )
        pixels_space = spaces.Dict({name: image_space for name in self._camera_names})

        self._action_dim = len(self._spec.joint_names)
        if obs_type == "pixels":
            self.observation_space = spaces.Dict({"pixels": pixels_space})
        elif obs_type == "pixels_agent_pos":
            self.observation_space = spaces.Dict(
                {
                    "pixels": pixels_space,
                    "agent_pos": spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(self._action_dim,),
                        dtype=np.float32,
                    ),
                }
            )
        else:
            raise NotImplementedError(
                f"obs_type {obs_type!r} 不支持；请使用 'pixels' 或 'pixels_agent_pos'。"
            )

        single_act = getattr(self._env, "single_action_space", self._env.action_space)
        if self._spec.is_bimanual:
            low = np.concatenate(
                [single_act[LEFT_AGENT_KEY].low, single_act[RIGHT_AGENT_KEY].low], axis=-1
            ).astype(np.float32)
            high = np.concatenate(
                [single_act[LEFT_AGENT_KEY].high, single_act[RIGHT_AGENT_KEY].high], axis=-1
            ).astype(np.float32)
        else:
            low = np.asarray(single_act.low, dtype=np.float32).reshape(-1)
            high = np.asarray(single_act.high, dtype=np.float32).reshape(-1)

        self.action_space = spaces.Box(
            low=low, high=high, shape=(self._action_dim,), dtype=np.float32
        )

    def _format_raw_obs(self, raw_obs: dict) -> dict:
        images = {}
        for name in self._camera_names:
            rgb = _to_numpy(raw_obs["sensor_data"][name]["rgb"]).astype(np.uint8)
            images[name] = rgb[0] if self.num_envs == 1 else rgb
        if self.obs_type == "pixels":
            return {"pixels": images}
        agent_pos = _to_numpy(raw_obs["agent"]["qpos"]).astype(np.float32)
        agent_pos = agent_pos[0] if self.num_envs == 1 else agent_pos
        return {"pixels": images, "agent_pos": agent_pos}

    def reset(self, seed: int | None = None, **kwargs) -> tuple[dict, dict]:
        super().reset(seed=seed)
        raw_obs, _ = self._env.reset(seed=seed)
        info = (
            {"is_success": False}
            if self.num_envs == 1
            else {"is_success": np.zeros(self.num_envs, dtype=bool)}
        )
        return self._format_raw_obs(raw_obs), info

    def step(
        self, action: np.ndarray
    ) -> tuple[dict, float | np.ndarray, bool | np.ndarray, bool | np.ndarray, dict[str, Any]]:
        act_arr = np.asarray(action, dtype=np.float32).reshape(self.num_envs, self._action_dim)
        env_action: Any = split_bimanual_action(act_arr) if self._spec.is_bimanual else act_arr
        raw_obs, reward, terminated, truncated, info = self._env.step(env_action)

        success = _to_numpy(info["success"]).reshape(self.num_envs).astype(bool)
        reward_batch = _to_numpy(reward).reshape(self.num_envs).astype(np.float32)
        terminated_batch = _to_numpy(terminated).reshape(self.num_envs).astype(bool) | success
        truncated_batch = _to_numpy(truncated).reshape(self.num_envs).astype(bool)
        observation = self._format_raw_obs(raw_obs)

        if self.num_envs != 1:
            out_info: dict[str, Any] = {
                "task": self.task,
                "is_success": success,
                "done": terminated_batch,
            }
            return observation, reward_batch, terminated_batch, truncated_batch, out_info

        is_success = bool(success[0])
        reward_out = float(reward_batch[0])
        terminated_out = bool(terminated_batch[0])
        truncated_out = bool(truncated_batch[0])
        out_info = {"task": self.task, "is_success": is_success, "done": terminated_out}
        for key, val in info.items():
            if key == "success":
                continue
            arr = _to_numpy(val).reshape(-1)
            if arr.size == 1:
                out_info[key] = float(arr[0])
        if terminated_out or truncated_out:
            out_info["final_info"] = {
                "task": self.task,
                "is_success": is_success,
                "done": True,
            }
            if self.auto_reset:
                self.reset()
        return observation, reward_out, terminated_out, truncated_out, out_info

    def render(self) -> np.ndarray:
        frame = _to_numpy(self._env.render())
        return frame[0].astype(np.uint8) if frame.ndim == 4 else frame.astype(np.uint8)

    def close(self) -> None:
        self._env.close()
