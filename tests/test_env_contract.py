"""nero_sim 对外契约测试：注册、命名空间隔离、单 URDF、单/双臂批量形状、RL 包装与口径往返。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PKG_ROOT = Path(__file__).resolve().parents[1]
DISTRIBUTED_ENVS = [
    "NeroPickCube-v1",
    "NeroPickPlaceBin-v1",
    "NeroBimanualHandover-v1",
]


def test_all_envs_registered():
    import gymnasium as gym

    import nero_sim  # noqa: F401

    for env_id in [*DISTRIBUTED_ENVS, "NeroSim-v1"]:
        assert env_id in gym.registry, f"{env_id} 未注册"


def test_no_toplevel_envs_namespace():
    code = "import nero_sim, sys; sys.exit(1 if 'envs' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_no_syspath_injection():
    hits = [
        p
        for p in (PKG_ROOT / "nero_sim").rglob("*.py")
        if "sys.path.insert" in p.read_text() or "sys.path.append" in p.read_text()
    ]
    assert hits == [], f"包内存在 sys.path 注入：{hits}"


def test_exactly_one_robot_urdf():
    urdfs = sorted(
        p.relative_to(PKG_ROOT).as_posix()
        for p in (PKG_ROOT / "nero_sim" / "robots").rglob("*.urdf")
    )
    assert urdfs == ["nero_sim/robots/assets/nero_gripper.urdf"], f"URDF 不唯一：{urdfs}"


def test_every_keyframe_within_joint_limits():
    from nero_sim.robots.nero import NERO, read_joint_limits

    limits = read_joint_limits()
    order = NERO.arm_joint_names + NERO.gripper_joint_names
    assert set(order) <= set(limits), f"URDF 缺关节：{set(order) - set(limits)}"

    for name, kf in NERO.keyframes.items():
        qpos = np.asarray(kf.qpos, dtype=float).reshape(-1)
        assert qpos.size == len(order)
        for joint, q in zip(order, qpos, strict=True):
            lo, hi = limits[joint]
            assert lo <= q <= hi, f"keyframe {name} 的 {joint}={q:.4f} 超出限位 [{lo}, {hi}]"


@pytest.mark.parametrize("env_id", DISTRIBUTED_ENVS)
def test_native_gpu_batch_reset_step_shapes(env_id):
    import gymnasium as gym
    import torch

    import nero_sim  # noqa: F401
    from nero_sim.robots.nero_bimanual import split_bimanual_action

    env = gym.make(
        env_id,
        num_envs=2,
        obs_mode="state",
        sim_backend="gpu",
        render_mode="all",
        domain_randomization=False,
        max_episode_steps=50,
    )
    try:
        obs, _ = env.reset(seed=0)
        u = env.unwrapped
        assert obs.shape[0] == 2
        if env_id == "NeroBimanualHandover-v1":
            action = split_bimanual_action(torch.zeros((2, 16), device=u.device))
        else:
            action = torch.zeros((2, 8), device=u.device)
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape[0] == 2 and reward.shape[0] == 2
        assert terminated.shape[0] == 2 and truncated.shape[0] == 2
        assert "success" in info
    finally:
        env.close()


@pytest.mark.parametrize("env_id,expected_act_dim", [
    ("NeroPickCube-v1", 8),
    ("NeroBimanualHandover-v1", 16),
])
def test_state_rl_env_returns_maniskill_vector_env(env_id, expected_act_dim):
    import torch
    from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

    from nero_sim import state_rl_env

    env = state_rl_env(env_id, num_envs=2)
    try:
        assert isinstance(env, ManiSkillVectorEnv)
        obs, _ = env.reset(seed=0)
        assert obs.shape[0] == 2
        assert env.single_action_space.shape == (expected_act_dim,)
        act = torch.zeros((2, expected_act_dim), device=env.unwrapped.device)
        obs, reward, *_ = env.step(act)
        assert obs.shape[0] == 2 and reward.shape[0] == 2
    finally:
        env.close()


def test_visual_rl_env_returns_maniskill_vector_env():
    from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

    from nero_sim import visual_rl_env

    env = visual_rl_env("NeroPickPlaceBin-v1", num_envs=2, image_size=32, render_size=64)
    try:
        assert isinstance(env, ManiSkillVectorEnv)
        obs, _ = env.reset(seed=0)
        assert obs["rgb"].shape == (2, 32, 32, 6)
    finally:
        env.close()


@pytest.mark.parametrize("n_cams", [2, 3])
def test_color_jitter_wrapper_jitters_each_camera_independently(n_cams):
    import gymnasium as gym
    import torch

    from nero_sim.wrappers import ColorJitterWrapper

    torch.manual_seed(0)
    single_cam = torch.randint(0, 256, (2, 8, 8, 3), dtype=torch.uint8)
    multi = torch.cat([single_cam] * n_cams, dim=-1)

    base = gym.Env()
    base.observation_space = gym.spaces.Dict(
        {"rgb": gym.spaces.Box(low=0, high=255, shape=(8, 8, 3 * n_cams), dtype="uint8")}
    )
    out = ColorJitterWrapper(base).observation({"rgb": multi.clone()})
    assert out["rgb"].shape == multi.shape
    assert not torch.equal(out["rgb"][..., :3], out["rgb"][..., 3:6])


def test_color_jitter_wrapper_rejects_non_multiple_of_three_channels():
    import gymnasium as gym
    import torch

    from nero_sim.wrappers import ColorJitterWrapper

    base = gym.Env()
    base.observation_space = gym.spaces.Dict(
        {"rgb": gym.spaces.Box(low=0, high=255, shape=(8, 8, 4), dtype="uint8")}
    )
    with pytest.raises(ValueError):
        ColorJitterWrapper(base).observation({"rgb": torch.zeros((2, 8, 8, 4), dtype=torch.uint8)})


@pytest.mark.parametrize(
    "task_id,expected_dim,expected_cams",
    [
        ("NeroPickPlaceBin-v1", 8, ["top", "wrist"]),
        ("NeroBimanualHandover-v1", 16, ["top", "wrist_left", "wrist_right"]),
    ],
)
def test_nero_sim_env_action_roundtrip(task_id, expected_dim, expected_cams):
    """绝对位置口径下，臂关节与 mimic 夹爪都应准确跟踪下发目标。"""
    import gymnasium as gym

    import nero_sim  # noqa: F401

    env = gym.make(
        "NeroSim-v1",
        task=task_id,
        episode_length=60,
        control_mode="pd_joint_pos",
        unit_convention="real",
    )
    try:
        obs, _ = env.reset(seed=0)
        assert sorted(obs["pixels"].keys()) == sorted(expected_cams)
        start = np.asarray(obs["agent_pos"], dtype=np.float32)
        assert start.shape == (expected_dim,)

        target = start.copy()
        target[0] += 0.15
        target[7] = 0.015  # 夹爪从 0.05m 合到 0.015m
        if expected_dim == 16:
            target[8] -= 0.15
            target[15] = 0.015
        target = np.clip(target, env.action_space.low, env.action_space.high)

        for _ in range(25):
            obs, *_ = env.step(target)
        got = np.asarray(obs["agent_pos"], dtype=np.float32)
        assert abs(got[0] - target[0]) < 0.04, f"左/单臂 joint1 停在 {got[0]}，目标 {target[0]}"
        assert abs(got[7] - target[7]) < 0.005, f"夹爪停在 {got[7]}m，目标 {target[7]}m"
        if expected_dim == 16:
            assert abs(got[8] - target[8]) < 0.04
            assert abs(got[15] - target[15]) < 0.005
    finally:
        env.close()


def test_rejects_invalid_unit_convention_and_half_resolution():
    import gymnasium as gym

    import nero_sim  # noqa: F401

    with pytest.raises(ValueError, match="unit_convention"):
        gym.make("NeroSim-v1", task="NeroPickPlaceBin-v1", unit_convention="deg")

    with pytest.raises(ValueError, match="observation_width"):
        gym.make("NeroSim-v1", task="NeroPickPlaceBin-v1", observation_width=320)
