"""RL 训练用观测包装与批量向量环境便利构造器。

提供 `state_rl_env` 与 `visual_rl_env`，均返回 ManiSkill 标准的 `ManiSkillVectorEnv`
（`ignore_terminations=True` 保证 PPO/SAC 固定 horizon 采样），对双臂 `MultiAgent`
自动把动作空间展平为 `(num_envs, 16)` 供标准连续控制 RL 算法直接消费。
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from mani_skill.utils.wrappers.flatten import FlattenRGBDObservationWrapper
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

from nero_sim._core import _make_maniskill
from nero_sim.config import get_task_spec
from nero_sim.robots.nero_bimanual import (
    LEFT_AGENT_KEY,
    RIGHT_AGENT_KEY,
    split_bimanual_action,
)


class FlattenBimanualActionWrapper(gym.ActionWrapper):
    """把双臂 `MultiAgent` 的字典动作空间展平为连续 16 维 Box 空间。"""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        base_single = env.unwrapped.single_action_space
        left_sp = base_single[LEFT_AGENT_KEY]
        right_sp = base_single[RIGHT_AGENT_KEY]
        low = np.concatenate([left_sp.low, right_sp.low], axis=-1).astype(np.float32)
        high = np.concatenate([left_sp.high, right_sp.high], axis=-1).astype(np.float32)
        self.single_action_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)
        self.action_space = gym.vector.utils.batch_space(
            self.single_action_space, env.unwrapped.num_envs
        )

    def action(self, action):
        return split_bimanual_action(action)


class DownsampleObsWrapper(gym.ObservationWrapper):
    """把 `(B, H, W, C)` 的 RGB 观测用 area 插值降采样到 `(target_size, target_size)`。"""

    def __init__(self, env: gym.Env, target_size: int):
        super().__init__(env)
        self.target_size = target_size
        old_rgb = self.observation_space["rgb"]
        channels = old_rgb.shape[-1]
        self.observation_space["rgb"] = gym.spaces.Box(
            low=0, high=255, shape=(target_size, target_size, channels), dtype=old_rgb.dtype
        )

    def observation(self, obs: dict) -> dict:
        rgb = obs["rgb"]
        if rgb.shape[-2] == self.target_size:
            return obs
        squeeze = rgb.dim() == 3
        if squeeze:
            rgb = rgb.unsqueeze(0)
        rgb = rgb.permute(0, 3, 1, 2)
        rgb = F.interpolate(
            rgb.float(), size=(self.target_size, self.target_size), mode="area"
        ).to(torch.uint8)
        rgb = rgb.permute(0, 2, 3, 1)
        if squeeze:
            rgb = rgb.squeeze(0)
        obs["rgb"] = rgb
        return obs


class ColorJitterWrapper(gym.ObservationWrapper):
    """按每路相机（每 3 通道）独立做随机颜色抖动，增强视觉策略泛化性。"""

    def __init__(
        self,
        env: gym.Env,
        brightness: float = 0.3,
        contrast: float = 0.3,
        saturation: float = 0.3,
        hue: float = 0.05,
    ):
        super().__init__(env)
        self.jitter = torchvision.transforms.ColorJitter(
            brightness, contrast, saturation, hue
        )

    def observation(self, obs: dict) -> dict:
        rgb = obs["rgb"]
        squeeze = rgb.dim() == 3
        if squeeze:
            rgb = rgb.unsqueeze(0)
        rgb = rgb.permute(0, 3, 1, 2).float() / 255.0
        num_channels = rgb.shape[1]
        if num_channels % 3 != 0:
            raise ValueError(
                f"ColorJitterWrapper 只接受通道数是 3 的整数倍的输入，收到 {num_channels} 通道。"
            )
        groups = [self.jitter(rgb[:, i : i + 3]) for i in range(0, num_channels, 3)]
        rgb = torch.cat(groups, dim=1).permute(0, 2, 3, 1)
        rgb = (rgb.clamp(0.0, 1.0) * 255.0).to(torch.uint8)
        if squeeze:
            rgb = rgb.squeeze(0)
        obs["rgb"] = rgb
        return obs


def visual_rl_env(
    task: str,
    num_envs: int,
    image_size: int = 64,
    render_size: int = 128,
    domain_randomization: bool = True,
    control_mode: str | None = None,
) -> ManiSkillVectorEnv:
    """构造视觉 RL 批量环境：展平 + 降采样 + 逐相机独立颜色抖动 + 向量化。"""
    spec = get_task_spec(task)
    raw = _make_maniskill(
        task,
        num_envs=num_envs,
        obs_mode="rgb",
        sensor_width=render_size,
        sensor_height=render_size,
        render_mode="all",
        domain_randomization=domain_randomization,
        control_mode=control_mode,
    )
    env: gym.Env = FlattenBimanualActionWrapper(raw) if spec.is_bimanual else raw
    env = FlattenRGBDObservationWrapper(env, rgb=True, depth=False, state=True)
    if render_size != image_size:
        env = DownsampleObsWrapper(env, target_size=image_size)
    env = ColorJitterWrapper(env)
    return ManiSkillVectorEnv(env, num_envs, ignore_terminations=True, record_metrics=True)


def state_rl_env(
    task: str,
    num_envs: int,
    domain_randomization: bool = True,
    control_mode: str | None = None,
) -> ManiSkillVectorEnv:
    """构造纯状态 RL 批量环境（跳过渲染管线，适合 PPO / SAC 高吞吐训练）。"""
    spec = get_task_spec(task)
    raw = _make_maniskill(
        task,
        num_envs=num_envs,
        obs_mode="state",
        sensor_width=128,
        sensor_height=128,
        render_mode="all",
        domain_randomization=domain_randomization,
        control_mode=control_mode,
    )
    env: gym.Env = FlattenBimanualActionWrapper(raw) if spec.is_bimanual else raw
    return ManiSkillVectorEnv(env, num_envs, ignore_terminations=True, record_metrics=True)
