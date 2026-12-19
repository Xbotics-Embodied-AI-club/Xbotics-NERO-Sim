"""单臂 NERO「抓取入盒」任务的脚本专家（PCHIP + 微分 IK）。"""

from __future__ import annotations

import numpy as np

from nero_sim.config import (
    BIN_BOTTOM_THICKNESS,
    CUBE_HALF_SIZE,
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    MAT_HEIGHT,
)
from nero_sim.experts.ik import DifferentialIKSolver, build_pchip_timeline
from nero_sim.tasks.pick_place_bin import NeroPickPlaceBinEnv


class PickPlaceBinExpert:
    """面向 `NeroPickPlaceBin-v1` 的单臂自动示范规划器。"""

    Z_PRE = 0.13
    Z_GRASP = -0.004
    Z_LIFT = 0.15
    Z_PLACE = 0.020
    Z_RETREAT = 0.14

    def __init__(self, env: NeroPickPlaceBinEnv):
        self.env = env
        self.ik = DifferentialIKSolver(env.agent)
        self._path: np.ndarray | None = None
        self._grips: list[float] = []
        self._quat: np.ndarray | None = None
        self._step = 0

    def plan(self) -> int:
        tcp_pose = self.env.agent.tcp_pose
        ee = tcp_pose.p[0].detach().cpu().numpy().copy()
        # 末端垂直朝下（+Z_ee -> -Z_world，两指沿 ±Y_world 张合），避免 rest 姿态前倾推走方块。
        self._quat = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

        cube = self.env.cube.pose.p[0].detach().cpu().numpy().copy()
        bin_p = self.env.bin.pose.p[0].detach().cpu().numpy().copy()
        place_pt = np.array(
            [bin_p[0], bin_p[1], MAT_HEIGHT + BIN_BOTTOM_THICKNESS + CUBE_HALF_SIZE],
            dtype=np.float32,
        )

        def shift_z(p: np.ndarray, dz: float) -> np.ndarray:
            q = p.copy()
            q[2] += dz
            return q

        seq = [
            (ee, GRIPPER_OPEN, 0),
            (shift_z(cube, self.Z_PRE), GRIPPER_OPEN, 24),
            (shift_z(cube, self.Z_GRASP), GRIPPER_OPEN, 22),
            (shift_z(cube, self.Z_GRASP), GRIPPER_CLOSE, 18),
            (shift_z(cube, self.Z_LIFT), GRIPPER_CLOSE, 22),
            (shift_z(place_pt, self.Z_PRE), GRIPPER_CLOSE, 26),
            (shift_z(place_pt, self.Z_PLACE), GRIPPER_CLOSE, 20),
            (shift_z(place_pt, self.Z_PLACE), GRIPPER_OPEN, 16),
            (shift_z(place_pt, self.Z_RETREAT), GRIPPER_OPEN, 20),
        ]
        self._path, self._grips = build_pchip_timeline(seq)
        self._step = 0
        return len(self._grips)

    def compute_action_8d(self) -> np.ndarray:
        if self._path is None or self._quat is None:
            raise RuntimeError("请先调用 plan() 再逐步求动作")
        idx = min(self._step, len(self._grips) - 1)
        act = self.ik.step_action_8d(self._path[idx], self._quat, self._grips[idx])
        self._step += 1
        return act
