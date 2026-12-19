"""基于 SAPIEN PinocchioModel 的阻尼最小二乘（DLS）微分 IK 与 PCHIP 轨迹插值。

单臂与双臂专家共用本求解器，不引入额外外部运动学依赖。
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from transforms3d.quaternions import qconjugate, qmult, quat2mat

from nero_sim.robots.nero import NERO, read_joint_limits


def build_pchip_timeline(
    seq: list[tuple[np.ndarray, float, int]],
) -> tuple[np.ndarray, list[float]]:
    """用单调分段三次 Hermite（PCHIP）插值笛卡尔路点并展开逐帧夹爪目标。

    Args:
        seq: `(pos_xyz, gripper_m, duration_steps)` 序列；首项 `duration_steps` 必须为 0。

    Returns:
        `(path, grips)`，长度均为总步数 `T`。
    """
    wps = np.stack([np.asarray(s[0], dtype=np.float64) for s in seq], axis=0)
    durs = [int(s[2]) for s in seq]
    t_knots = np.cumsum(durs, dtype=np.float64)
    total = int(t_knots[-1])
    t_eval = np.arange(1, total + 1, dtype=np.float64)
    path = PchipInterpolator(t_knots, wps, axis=0)(t_eval).astype(np.float32)
    grips: list[float] = []
    for idx in range(1, len(seq)):
        grips.extend([float(seq[idx][1])] * durs[idx])
    return path, grips


def _quat_error_rotvec(q_curr_wxyz: np.ndarray, q_des_wxyz: np.ndarray) -> np.ndarray:
    """计算从 `q_curr` 到 `q_des` 的三维旋转误差向量（与目标同参考系）。"""
    q_err = np.asarray(qmult(q_des_wxyz, qconjugate(q_curr_wxyz)), dtype=np.float64)
    if q_err[0] < 0.0:
        q_err = -q_err
    sin_half = float(np.linalg.norm(q_err[1:4]))
    if sin_half < 1e-8:
        return 2.0 * q_err[1:4]
    angle = 2.0 * float(np.arctan2(sin_half, q_err[0]))
    return (angle / sin_half) * q_err[1:4]


class DifferentialIKSolver:
    """面向 `NERO` 7-DoF 机械臂的阻尼最小二乘微分逆运动学求解器。"""

    def __init__(
        self,
        agent: NERO,
        damping: float = 0.05,
        max_step_rad: float = 0.18,
    ):
        self.agent = agent
        self.damping = float(damping)
        self.max_step_rad = float(max_step_rad)
        self._pmodel = agent.robot.create_pinocchio_model()
        link_names = [link.name for link in agent.robot.get_links()]
        self._ee_link_idx = link_names.index("gripper_base")
        self._arm_indices = np.asarray(agent._arm_joint_indices, dtype=np.int64)
        limits = read_joint_limits()
        self._q_lo = np.array([limits[n][0] for n in agent.arm_joint_names], dtype=np.float64)
        self._q_hi = np.array([limits[n][1] for n in agent.arm_joint_names], dtype=np.float64)

    def step_action_8d(
        self,
        des_tcp_pos_w: np.ndarray,
        des_tcp_quat_w: np.ndarray,
        grip_des_m: float,
    ) -> np.ndarray:
        """根据当前关节态计算一步 8 维绝对关节目标 `[joint1..joint7, gripper_m]`。"""
        q_full = self.agent.robot.get_qpos()[0].detach().cpu().numpy().astype(np.float64)
        self._pmodel.compute_full_jacobian(q_full)
        # local=True 给出 gripper_base 自身原点、局部系下的几何雅可比，再旋到世界系并搬运到指尖 TCP。
        jac_loc = self._pmodel.get_link_jacobian(self._ee_link_idx, local=True)[:, self._arm_indices]

        ee_base_pose = self.agent.gripper_base_link.pose
        ee_base_pos = ee_base_pose.p[0].detach().cpu().numpy().astype(np.float64)
        ee_base_quat = ee_base_pose.q[0].detach().cpu().numpy().astype(np.float64)
        r_ee_w = quat2mat(ee_base_quat)
        jac_w = np.empty_like(jac_loc)
        jac_w[:3, :] = r_ee_w @ jac_loc[:3, :]
        jac_w[3:6, :] = r_ee_w @ jac_loc[3:6, :]

        tcp_pose = self.agent.tcp_pose
        tcp_pos = tcp_pose.p[0].detach().cpu().numpy().astype(np.float64)
        tcp_quat = tcp_pose.q[0].detach().cpu().numpy().astype(np.float64)

        rx, ry, rz = tcp_pos - ee_base_pos
        skew = np.array([[0.0, -rz, ry], [rz, 0.0, -rx], [-ry, rx, 0.0]], dtype=np.float64)
        jac_w[:3, :] = jac_w[:3, :] - skew @ jac_w[3:6, :]

        pos_err = np.asarray(des_tcp_pos_w, dtype=np.float64) - tcp_pos
        rot_err = _quat_error_rotvec(tcp_quat, np.asarray(des_tcp_quat_w, dtype=np.float64))
        err = np.concatenate([pos_err, rot_err], axis=0)

        jjt = jac_w @ jac_w.T + (self.damping**2) * np.eye(6, dtype=np.float64)
        dq = jac_w.T @ np.linalg.solve(jjt, err)
        dq = np.clip(dq, -self.max_step_rad, self.max_step_rad)

        q_curr = q_full[self._arm_indices]
        q_cmd = np.clip(q_curr + dq, self._q_lo, self._q_hi).astype(np.float32)
        return np.concatenate([q_cmd, np.array([float(grip_des_m)], dtype=np.float32)], axis=0)
