"""6-DoF manipulator forward kinematics, Jacobian, and DLS inverse kinematics.

Matches the exact link lengths and joint axes defined in assets/urdf/arm_6dof.urdf.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple
import numpy as np


# Link dimensions (meters) matching assets/urdf/arm_6dof.urdf
Z_BASE = 0.12
L1 = 0.425
L2 = 0.392
L3 = 0.095
L4 = 0.085
L_EEF = 0.11

JOINT_LOWER = np.array([-np.pi, -2.356, -2.618, -np.pi, -2.618, -np.pi], dtype=float)
JOINT_UPPER = np.array([np.pi, 2.356, 2.618, np.pi, 2.618, np.pi], dtype=float)
JOINT_VEL_LIMIT = np.array([3.14, 3.14, 3.14, 4.0, 4.0, 5.0], dtype=float)

# Default home posture with end-effector hovering cleanly above tabletop
HOME_JOINTS = np.array([0.0, 0.35, 1.10, 0.0, 1.69159265, 0.0], dtype=float)


def _rot_x(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def _rot_y(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def _rot_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _make_tf(rot: np.ndarray, trans: Sequence[float]) -> np.ndarray:
    t = np.eye(4, dtype=float)
    t[:3, :3] = rot
    t[:3, 3] = np.asarray(trans, dtype=float)
    return t


def rotation_matrix_to_rpy(rot: np.ndarray) -> List[float]:
    """Extract extrinsic XYZ roll-pitch-yaw angles (radians) from a 3x3 rotation matrix."""
    sy = np.sqrt(rot[0, 0] ** 2 + rot[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        roll = float(np.arctan2(rot[2, 1], rot[2, 2]))
        pitch = float(np.arctan2(-rot[2, 0], sy))
        yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
    else:
        roll = float(np.arctan2(-rot[1, 2], rot[1, 1]))
        pitch = float(np.arctan2(-rot[2, 0], sy))
        yaw = 0.0
    return [roll, pitch, yaw]


def rpy_to_rotation_matrix(rpy: Sequence[float]) -> np.ndarray:
    """Build 3x3 rotation matrix from extrinsic XYZ roll-pitch-yaw angles."""
    return _rot_z(float(rpy[2])) @ _rot_y(float(rpy[1])) @ _rot_x(float(rpy[0]))


def forward_kinematics_chain(q: Sequence[float]) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Compute end-effector 4x4 transform and intermediate link positions in world frame."""
    q_arr = np.asarray(q, dtype=float)
    if q_arr.shape != (6,):
        raise ValueError(f"Expected 6 joint angles, got shape {q_arr.shape}")

    transforms = [
        _make_tf(_rot_z(q_arr[0]), [0.0, 0.0, Z_BASE]),
        _make_tf(_rot_y(q_arr[1]), [0.0, 0.0, 0.0]),
        _make_tf(_rot_y(q_arr[2]), [0.0, 0.0, L1]),
        _make_tf(_rot_x(q_arr[3]), [0.0, 0.0, L2]),
        _make_tf(_rot_y(q_arr[4]), [0.0, 0.0, L3]),
        _make_tf(_rot_z(q_arr[5]), [0.0, 0.0, L4]),
        _make_tf(np.eye(3), [0.0, 0.0, L_EEF]),
    ]

    cur = np.eye(4, dtype=float)
    link_positions: List[np.ndarray] = [np.array([0.0, 0.0, 0.0])]
    for tf in transforms:
        cur = cur @ tf
        link_positions.append(cur[:3, 3].copy())
    return cur, link_positions


def forward_kinematics(q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Return (eef_pos_3d, eef_rot_3x3) for joint configuration q."""
    tf, _ = forward_kinematics_chain(q)
    return tf[:3, 3].copy(), tf[:3, :3].copy()


def _orientation_error(r_cur: np.ndarray, r_des: np.ndarray) -> np.ndarray:
    """SO(3) axis-angle error vector rotating r_cur toward r_des."""
    r_err = r_des @ r_cur.T
    trace = np.clip((np.trace(r_err) - 1.0) * 0.5, -1.0, 1.0)
    angle = float(np.arccos(trace))
    if angle < 1e-6:
        return 0.5 * np.array([
            r_err[2, 1] - r_err[1, 2],
            r_err[0, 2] - r_err[2, 0],
            r_err[1, 0] - r_err[0, 1],
        ])
    sin_a = np.sin(angle)
    if abs(sin_a) < 1e-5:
        # Near pi rotation
        axis = np.sqrt(np.maximum((np.diag(r_err) + 1.0) * 0.5, 0.0))
        return angle * axis
    axis = np.array([
        r_err[2, 1] - r_err[1, 2],
        r_err[0, 2] - r_err[2, 0],
        r_err[1, 0] - r_err[0, 1],
    ]) / (2.0 * sin_a)
    return angle * axis


def solve_ik_dls(
    target_pos: Sequence[float],
    target_rot: np.ndarray | None = None,
    q_init: Sequence[float] | None = None,
    max_iters: int = 80,
    tol: float = 1e-4,
    damping: float = 0.03,
) -> Tuple[np.ndarray, float, bool]:
    """Solve 6-DoF inverse kinematics via Damped Least Squares (Levenberg-Marquardt).

    If target_rot is None, enforces top-down grasp orientation (tool +Z pointing -Z world).
    Returns (q_solution, pos_error_m, converged).
    """
    t_pos = np.asarray(target_pos, dtype=float)
    if target_rot is None:
        # Top-down tool orientation: Ry(pi) -> +Z points down
        t_rot = _rot_y(np.pi)
    else:
        t_rot = np.asarray(target_rot, dtype=float)

    seeds: List[np.ndarray] = []
    if q_init is not None:
        seeds.append(np.asarray(q_init, dtype=float).copy())
    # Analytical yaw alignment seed helps avoid elbow/base local minima
    yaw = float(np.arctan2(t_pos[1], max(abs(t_pos[0]), 1e-4) if t_pos[0] >= 0 else t_pos[0]))
    yaw_seed = np.array([yaw, 0.45, 1.05, 0.0, np.pi - 1.50, -yaw], dtype=float)
    seeds.append(np.clip(yaw_seed, JOINT_LOWER, JOINT_UPPER))
    seeds.append(HOME_JOINTS.copy())

    best_q = seeds[0].copy()
    best_err = float("inf")
    eps = 1e-5

    for seed in seeds:
        q = seed.copy()
        for _ in range(max_iters):
            pos, rot = forward_kinematics(q)
            e_pos = t_pos - pos
            e_rot = _orientation_error(rot, t_rot) * 0.45
            err_vec = np.concatenate([e_pos, e_rot])
            pos_err = float(np.linalg.norm(e_pos))
            if pos_err < best_err:
                best_err = pos_err
                best_q = q.copy()
            if pos_err < tol and np.linalg.norm(e_rot) < 0.02:
                return q, pos_err, True

            # Numerical 6x6 Jacobian
            jac = np.zeros((6, 6), dtype=float)
            for i in range(6):
                q_p = q.copy()
                q_p[i] += eps
                pos_p, rot_p = forward_kinematics(q_p)
                jac[:3, i] = (pos_p - pos) / eps
                jac[3:, i] = _orientation_error(rot, rot_p) / eps

            # Damped least squares step
            jj_t = jac @ jac.T + (damping ** 2) * np.eye(6)
            dq = jac.T @ np.linalg.solve(jj_t, err_vec)
            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.35:
                dq *= 0.35 / step_norm
            q = np.clip(q + dq, JOINT_LOWER, JOINT_UPPER)

        pos_f, _ = forward_kinematics(q)
        pos_err_f = float(np.linalg.norm(t_pos - pos_f))
        if pos_err_f < best_err:
            best_err = pos_err_f
            best_q = q.copy()
        if best_err < 2e-3:
            break

    return best_q, best_err, best_err < 5e-3


def clamp_joint_limits(q: Sequence[float]) -> Tuple[np.ndarray, bool]:
    """Clamp joint positions to URDF limits and return whether clamping occurred."""
    arr = np.asarray(q, dtype=float)
    clamped = np.clip(arr, JOINT_LOWER, JOINT_UPPER)
    violated = bool(np.any(np.abs(arr - clamped) > 1e-6))
    return clamped, violated
