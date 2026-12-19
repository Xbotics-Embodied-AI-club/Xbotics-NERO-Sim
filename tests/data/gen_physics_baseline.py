"""在 GPU worker 上生成物理回归基线 `physics_baseline.json`。"""

from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import nero_sim  # noqa: F401
from nero_sim.robots.nero_bimanual import split_bimanual_action

ENV_IDS = [
    "NeroPickCube-v1",
    "NeroPickPlaceBin-v1",
    "NeroBimanualHandover-v1",
]


def main() -> None:
    out_path = Path(__file__).resolve().parent / "physics_baseline.json"
    records: dict[str, dict[str, list[float]]] = {}
    for env_id in ENV_IDS:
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
                qpos = np.concatenate(
                    [
                        u.left_agent.robot.get_qpos()[0].cpu().numpy(),
                        u.right_agent.robot.get_qpos()[0].cpu().numpy(),
                    ]
                )
            else:
                qpos = u.agent.robot.get_qpos()[0].cpu().numpy()
            records[env_id] = {
                "qpos": qpos.tolist(),
                "cube_p": u.cube.pose.p[0].cpu().numpy().tolist(),
                "cube_q": u.cube.pose.q[0].cpu().numpy().tolist(),
            }
        finally:
            env.close()

    out_path.write_text(json.dumps(records, indent=2) + "\n")
    print(f"已写入物理回归基线：{out_path}")


if __name__ == "__main__":
    main()
