"""6-DoF 机械臂正运动学（FK）、数值雅可比与阻尼最小二乘逆运动学（DLS-IK）求解模块。

连杆尺寸与关节轴方向严格对应 assets/urdf/arm_6dof.urdf。
"""

import numpy as np


# 机械臂连杆几何参数（单位：米），与 arm_6dof.urdf 一致
Z_BASE = 0.12
L1 = 0.425
L2 = 0.392
L3 = 0.095
L4 = 0.085
L_EEF = 0.11

# 关节位置与速度物理限位（单位：rad、rad/s）
JOINT_LOWER = np.array([-np.pi, -2.356, -2.618, -np.pi, -2.618, -np.pi], dtype=float)
JOINT_UPPER = np.array([np.pi, 2.356, 2.618, np.pi, 2.618, np.pi], dtype=float)
JOINT_VEL_LIMIT = np.array([3.14, 3.14, 3.14, 4.0, 4.0, 5.0], dtype=float)

# 默认初始悬停姿态：末端保持在桌面安全高度上方且垂直向下
HOME_JOINTS = np.array([0.0, 0.35, 1.10, 0.0, 1.69159265, 0.0], dtype=float)


def _rot_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def _rot_y(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def _rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _make_tf(rot, trans):
    """由 3x3 旋转矩阵与 3 维平移向量构造 4x4 齐次变换矩阵。"""
    t = np.eye(4, dtype=float)
    t[:3, :3] = rot
    t[:3, 3] = np.asarray(trans, dtype=float)
    return t


def rotation_matrix_to_rpy(rot):
    """将 3x3 旋转矩阵转换为外旋 XYZ 欧拉角 [roll, pitch, yaw]（弧度）。"""
    sy = np.sqrt(rot[0, 0] ** 2 + rot[1, 0] ** 2)
    if sy >= 1e-6:
        roll = float(np.arctan2(rot[2, 1], rot[2, 2]))
        pitch = float(np.arctan2(-rot[2, 0], sy))
        yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
    else:
        # 俯仰角接近 +-90 度万向锁奇异情况
        roll = float(np.arctan2(-rot[1, 2], rot[1, 1]))
        pitch = float(np.arctan2(-rot[2, 0], sy))
        yaw = 0.0
    return [roll, pitch, yaw]


def rpy_to_rotation_matrix(rpy):
    """由外旋 XYZ 欧拉角 [roll, pitch, yaw] 构造 3x3 旋转矩阵。"""
    return _rot_z(rpy[2]) @ _rot_y(rpy[1]) @ _rot_x(rpy[0])


def forward_kinematics_chain(q):
    """计算末端 4x4 世界位姿矩阵及各连杆关键点世界坐标（用于碰撞检测）。"""
    q_arr = np.asarray(q, dtype=float)
    if q_arr.shape != (6,):
        raise ValueError(f"需要 6 维关节角，当前维度为 {q_arr.shape}")

    # 依次累乘 6 个关节与末端工具偏移的齐次变换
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
    link_positions = [np.array([0.0, 0.0, 0.0])]
    for tf in transforms:
        cur = cur @ tf
        link_positions.append(cur[:3, 3].copy())
    return cur, link_positions


def forward_kinematics(q):
    """返回末端位置向量 eef_pos 与姿态矩阵 eef_rot。"""
    tf, _ = forward_kinematics_chain(q)
    return tf[:3, 3].copy(), tf[:3, :3].copy()


def _orientation_error(r_cur, r_des):
    """计算将当前姿态 r_cur 旋转至目标姿态 r_des 所需的 SO(3) 轴角误差向量。"""
    r_err = r_des @ r_cur.T
    trace = np.clip((np.trace(r_err) - 1.0) * 0.5, -1.0, 1.0)
    angle = float(np.arccos(trace))
    skew_vec = np.array(
        [
            r_err[2, 1] - r_err[1, 2],
            r_err[0, 2] - r_err[2, 0],
            r_err[1, 0] - r_err[0, 1],
        ]
    )
    if angle < 1e-6:
        return 0.5 * skew_vec

    sin_a = np.sin(angle)
    if abs(sin_a) < 1e-5:
        # 旋转角接近 pi 时从对角元素提取旋转轴
        axis = np.sqrt(np.maximum((np.diag(r_err) + 1.0) * 0.5, 0.0))
        return angle * axis

    return angle * (skew_vec / (2.0 * sin_a))


def solve_ik_dls(
    target_pos,
    target_rot=None,
    q_init=None,
    max_iters=80,
    tol=1e-4,
    damping=0.03,
):
    """使用阻尼最小二乘法（DLS）求解 6-DoF 逆运动学。

    若未指定 target_rot，默认采用顶视垂直向下抓取姿态（工具 +Z 指向世界 -Z）。
    返回 (关节角解, 位置残差米, 是否收敛)。
    """
    t_pos = np.asarray(target_pos, dtype=float)
    # Ry(pi) 对应工具坐标系 +Z 垂直指向桌面（世界 -Z）
    t_rot = _rot_y(np.pi) if target_rot is None else np.asarray(target_rot, dtype=float)

    # 准备多组初始种子（当前角、解析偏航角估计、默认悬停角）以避开局部极小值
    seeds = []
    if q_init is not None:
        seeds.append(np.asarray(q_init, dtype=float).copy())
    yaw_x = max(abs(t_pos[0]), 1e-4) if t_pos[0] >= 0 else t_pos[0]
    yaw = float(np.arctan2(t_pos[1], yaw_x))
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

            # 数值有限差分构造 6x6 雅可比矩阵
            jac = np.zeros((6, 6), dtype=float)
            for i in range(6):
                q_p = q.copy()
                q_p[i] += eps
                pos_p, rot_p = forward_kinematics(q_p)
                jac[:3, i] = (pos_p - pos) / eps
                jac[3:, i] = _orientation_error(rot, rot_p) / eps

            # 阻尼最小二乘增量更新并限制单步最大变化量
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


def clamp_joint_limits(q):
    """将关节角截断到 URDF 物理限位内，并返回 (截断后关节角, 是否发生越限)。"""
    arr = np.asarray(q, dtype=float)
    clamped = np.clip(arr, JOINT_LOWER, JOINT_UPPER)
    violated = bool(np.any(np.abs(arr - clamped) > 1e-6))
    return clamped, violated
