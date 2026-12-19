"""物理回归门：三个分发环境在固定动作序列后的末态与基线逐位比对。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

BASELINE_PATH = Path(__file__).resolve().parent / "data" / "physics_baseline.json"
ENV_IDS = [
    "NeroPickCube-v1",
    "NeroPickPlaceBin-v1",
    "NeroBimanualHandover-v1",
]


def _load_baseline() -> dict:
    if not BASELINE_PATH.exists():
        pytest.fail(f"缺少物理回归基线：{BASELINE_PATH}，请先在 GPU worker 上运行 gen_physics_baseline.py")
    return json.loads(BASELINE_PATH.read_text())


def _align_quaternion_sign(actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
    if float(np.dot(actual, expected)) < 0.0:
        return -actual
    return actual


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_matches_physics_baseline(env_id):
    baseline = _load_baseline()
    assert env_id in baseline, f"基线缺少环境 {env_id}"
    expected = baseline[env_id]
    for key in ("qpos", "cube_p", "cube_q"):
        assert key in expected, f"{env_id} 基线缺少字段 {key}"

    import gymnasium as gym
    import torch

    import nero_sim  # noqa: F401
    from nero_sim.robots.nero_bimanual import split_bimanual_action

    env = gym.make(
        env_id,
        num_envs=1,
        obs_mode="state",
        sim_backend="gpu",
        render_mode="all",
        domain_randomization=False,
        max_episode_steps=100,
    )
    try:
        env.reset(seed=0)
        u = env.unwrapped
        is_bi = env_id == "NeroBimanualHandover-v1"
        dim = 16 if is_bi else 8
        raw_act = torch.zeros((1, dim), device=u.device)
        for i in range(10):
            raw_act[:] = 0.02 * (i % 3 - 1)
            action = split_bimanual_action(raw_act) if is_bi else raw_act
            env.step(action)

        if is_bi:
            actual_qpos = np.concatenate(
                [
                    u.left_agent.robot.get_qpos()[0].cpu().numpy(),
                    u.right_agent.robot.get_qpos()[0].cpu().numpy(),
                ]
            )
        else:
            actual_qpos = u.agent.robot.get_qpos()[0].cpu().numpy()
        actual_p = u.cube.pose.p[0].cpu().numpy()
        actual_q = u.cube.pose.q[0].cpu().numpy()

        np.testing.assert_allclose(actual_qpos, expected["qpos"], atol=1e-5)
        np.testing.assert_allclose(actual_p, expected["cube_p"], atol=1e-5)
        aligned_q = _align_quaternion_sign(actual_q, np.asarray(expected["cube_q"]))
        np.testing.assert_allclose(aligned_q, expected["cube_q"], atol=1e-5)
    finally:
        env.close()
