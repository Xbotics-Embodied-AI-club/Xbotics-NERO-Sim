"""双臂 NERO 跨区接力放盘任务的脚本专家（PCHIP + 微分 IK）。"""

from __future__ import annotations

import numpy as np

from nero_sim.config import (
    CUBE_HALF_SIZE,
    DEFAULT_ARM_QPOS,
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    HANDOVER_PAD_HEIGHT,
    HANDOVER_XY,
    MAT_HEIGHT,
    PLATE_BASE_HEIGHT,
)
from nero_sim.experts.ik import DifferentialIKSolver, build_pchip_timeline
from nero_sim.tasks.bimanual_handover import NeroBimanualHandoverEnv


class BimanualHandoverExpert:
    """面向 `NeroBimanualHandover-v1` 的双臂接力自动示范规划器。

    左臂抓取左区红块放至中央交接垫并撤回待机位；右臂待左臂安全撤离后从交接垫接手，
    放入右侧随机位姿的陶瓷圆盘并撤离。
    """

    Z_PRE = 0.135
    Z_GRASP = 0.002
    Z_LIFT = 0.155
    Z_PLACE_PAD = 0.010
    Z_PLACE_PLATE = 0.014
    Z_RETREAT = 0.145

    def __init__(self, env: NeroBimanualHandoverEnv):
        self.env = env
        self.ik_l = DifferentialIKSolver(env.left_agent)
        self.ik_r = DifferentialIKSolver(env.right_agent)
        self._path_l: np.ndarray | None = None
        self._grips_l: list[float] = []
        self._quat_l: np.ndarray | None = None
        self._path_r: np.ndarray | None = None
        self._grips_r: list[float] = []
        self._quat_r: np.ndarray | None = None
        self._home_q = np.array(DEFAULT_ARM_QPOS, dtype=np.float32)
        self._t_phase2_start = 0
        self._step = 0

    def plan(self) -> int:
        tcp_l = self.env.left_agent.tcp_pose
        tcp_r = self.env.right_agent.tcp_pose
        ee_l = tcp_l.p[0].detach().cpu().numpy().copy()
        ee_r = tcp_r.p[0].detach().cpu().numpy().copy()
        # 双臂末端统一垂直朝下（+Z_ee -> -Z_world），消除前倾角引起的抓取侧滑。
        self._quat_l = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        self._quat_r = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

        red = self.env.cube.pose.p[0].detach().cpu().numpy().copy()
        plate = self.env.plate.pose.p[0].detach().cpu().numpy().copy()

        handover_pt = np.array(
            [HANDOVER_XY[0], HANDOVER_XY[1], MAT_HEIGHT + HANDOVER_PAD_HEIGHT + CUBE_HALF_SIZE],
            dtype=np.float32,
        )
        plate_pt = np.array(
            [plate[0], plate[1], plate[2] + PLATE_BASE_HEIGHT + CUBE_HALF_SIZE],
            dtype=np.float32,
        )

        def shift_z(p: np.ndarray, dz: float) -> np.ndarray:
            q = p.copy()
            q[2] += dz
            return q

        seq_l = [
            (ee_l, GRIPPER_OPEN, 0),
            (shift_z(red, self.Z_PRE), GRIPPER_OPEN, 22),
            (shift_z(red, self.Z_GRASP), GRIPPER_OPEN, 20),
            (shift_z(red, self.Z_GRASP), GRIPPER_CLOSE, 16),
            (shift_z(red, self.Z_LIFT), GRIPPER_CLOSE, 20),
            (shift_z(handover_pt, self.Z_PRE), GRIPPER_CLOSE, 24),
            (shift_z(handover_pt, self.Z_PLACE_PAD), GRIPPER_CLOSE, 18),
            (shift_z(handover_pt, self.Z_PLACE_PAD), GRIPPER_OPEN, 14),
            (shift_z(handover_pt, self.Z_RETREAT), GRIPPER_OPEN, 16),
            (ee_l, GRIPPER_OPEN, 22),
        ]
        self._path_l, self._grips_l = build_pchip_timeline(seq_l)
        t_left_retreat_begin = 22 + 20 + 16 + 20 + 24 + 18 + 14  # step 134
        self._t_phase2_start = t_left_retreat_begin + 16  # step 150

        seq_r = [
            (ee_r, GRIPPER_OPEN, 0),
            (shift_z(handover_pt, self.Z_PRE), GRIPPER_OPEN, 24),
            (shift_z(handover_pt, self.Z_GRASP), GRIPPER_OPEN, 20),
            (shift_z(handover_pt, self.Z_GRASP), GRIPPER_CLOSE, 16),
            (shift_z(handover_pt, self.Z_LIFT), GRIPPER_CLOSE, 20),
            (shift_z(plate_pt, self.Z_PRE), GRIPPER_CLOSE, 24),
            (shift_z(plate_pt, self.Z_PLACE_PLATE), GRIPPER_CLOSE, 18),
            (shift_z(plate_pt, self.Z_PLACE_PLATE), GRIPPER_OPEN, 14),
            (shift_z(plate_pt, self.Z_RETREAT), GRIPPER_OPEN, 18),
        ]
        self._path_r, self._grips_r = build_pchip_timeline(seq_r)
        self._step = 0
        return self._t_phase2_start + len(self._grips_r)

    def compute_action_16d(self) -> np.ndarray:
        if (
            self._path_l is None
            or self._path_r is None
            or self._quat_l is None
            or self._quat_r is None
        ):
            raise RuntimeError("请先调用 plan() 再逐步求动作")

        if self._step < len(self._grips_l):
            act_l = self.ik_l.step_action_8d(
                self._path_l[self._step], self._quat_l, self._grips_l[self._step]
            )
        else:
            act_l = np.concatenate([self._home_q, np.array([GRIPPER_OPEN], dtype=np.float32)])

        if self._step < self._t_phase2_start:
            act_r = np.concatenate([self._home_q, np.array([GRIPPER_OPEN], dtype=np.float32)])
        else:
            r_idx = min(self._step - self._t_phase2_start, len(self._grips_r) - 1)
            if self._step == self._t_phase2_start:
                c_now = self.env.cube.pose.p[0].detach().cpu().numpy().copy()
                self._path_r[:80, 0] += c_now[0] - HANDOVER_XY[0]
                self._path_r[:80, 1] += c_now[1] - HANDOVER_XY[1]
            act_r = self.ik_r.step_action_8d(
                self._path_r[r_idx], self._quat_r, self._grips_r[r_idx]
            )

        self._step += 1
        return np.concatenate([act_l, act_r], axis=0)
