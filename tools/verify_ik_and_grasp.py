"""验收单臂「抓取入盒」与双臂「跨区接力放盘」的 IK 可达性、夹爪抓取与多视角渲染。

用法（在 GPU worker 上运行）：
    python tools/verify_ik_and_grasp.py --episodes 5 --save-dir /tmp/nero_sim_preview
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np

import nero_sim  # noqa: F401
from nero_sim.config import TASK_BIMANUAL_HANDOVER, TASK_PICK_PLACE_BIN
from nero_sim.experts import BimanualHandoverExpert, PickPlaceBinExpert
from nero_sim.robots.nero_bimanual import split_bimanual_action


def _save_preview(obs: dict, showcase: np.ndarray | None, path: Path) -> None:
    cams = obs["sensor_data"]
    panels = []
    if showcase is not None:
        panels.append(cv2.resize(showcase, (320, 240)))
    for name in sorted(cams.keys()):
        rgb = cams[name]["rgb"][0].detach().cpu().numpy().astype(np.uint8)
        panels.append(cv2.resize(rgb, (320, 240)))
    grid = np.concatenate(panels, axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def run_single(episodes: int, save_dir: Path | None) -> tuple[int, int]:
    env = gym.make(
        TASK_PICK_PLACE_BIN,
        num_envs=1,
        obs_mode="rgb",
        sim_backend="physx_cpu",
        render_mode="rgb_array",
        control_mode="pd_joint_pos",
    )
    ok_count = 0
    try:
        u = env.unwrapped
        expert = PickPlaceBinExpert(u)
        for ep in range(episodes):
            obs, _ = env.reset(seed=100 + ep)
            total = expert.plan()
            if save_dir is not None and ep == 0:
                _save_preview(obs, u.render()[0].detach().cpu().numpy(), save_dir / "single_start.png")
            ep_ok = False
            grasped_steps = 0
            for step in range(total):
                act = expert.compute_action_8d()
                obs, _r, _term, _trunc, info = env.step(act[None, :])
                grasped_steps += int(bool(info["is_grasped"][0]))
                if save_dir is not None and ep == 0 and step == 65:
                    _save_preview(obs, u.render()[0].detach().cpu().numpy(), save_dir / "single_grasp.png")
                if bool(info["success"][0]):
                    ep_ok = True
            if save_dir is not None and ep == 0:
                _save_preview(obs, u.render()[0].detach().cpu().numpy(), save_dir / "single_end.png")
            ok_count += int(ep_ok)
            print(
                f"[single ep={ep}] success={ep_ok} grasped_steps={grasped_steps} "
                f"in_bin={bool(info['in_bin_xy'][0])} on_floor={bool(info['on_bin_floor'][0])}"
            )
    finally:
        env.close()
    return ok_count, episodes


def run_bimanual(episodes: int, save_dir: Path | None) -> tuple[int, int]:
    env = gym.make(
        TASK_BIMANUAL_HANDOVER,
        num_envs=1,
        obs_mode="rgb",
        sim_backend="physx_cpu",
        render_mode="rgb_array",
        control_mode="pd_joint_pos",
    )
    ok_count = 0
    try:
        u = env.unwrapped
        expert = BimanualHandoverExpert(u)
        for ep in range(episodes):
            obs, _ = env.reset(seed=200 + ep)
            total = expert.plan()
            if save_dir is not None and ep == 0:
                _save_preview(obs, u.render()[0].detach().cpu().numpy(), save_dir / "bi_start.png")
            ep_ok = False
            for step in range(total):
                act = expert.compute_action_16d()
                obs, _r, _term, _trunc, info = env.step(split_bimanual_action(act[None, :]))
                if save_dir is not None and ep == 0 and step == 140:
                    _save_preview(obs, u.render()[0].detach().cpu().numpy(), save_dir / "bi_handover.png")
                if bool(info["success"][0]):
                    ep_ok = True
            if save_dir is not None and ep == 0:
                _save_preview(obs, u.render()[0].detach().cpu().numpy(), save_dir / "bi_end.png")
            ok_count += int(ep_ok)
            print(
                f"[bimanual ep={ep}] success={ep_ok} ho={bool(info['handover_reached'][0])} "
                f"xy_err={float(info['xy_dist'][0])*1000:.1f}mm z_err={float(info['z_err'][0])*1000:.1f}mm"
            )
    finally:
        env.close()
    return ok_count, episodes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--save-dir", type=Path, default=None)
    args = parser.parse_args()
    s_ok, s_n = run_single(args.episodes, args.save_dir)
    b_ok, b_n = run_bimanual(args.episodes, args.save_dir)
    print(f"Summary: single={s_ok}/{s_n}, bimanual={b_ok}/{b_n}")


if __name__ == "__main__":
    main()
