"""轻量级 6-DoF 本地运动学与刚体抓取仿真后端。

无需 GPU 或 Isaac Sim 容器即可完成确定性物理步进、AABB 碰撞检测、夹爪抓取滑移、
观测噪声/控制延迟注入以及完整快照回放，适用于本地开发与无 GPU CI 回归。
"""

from collections import deque
import copy
import numpy as np

from simeval_robo.backends.base import SimBackend
from simeval_robo.core.kinematics import (
    HOME_JOINTS,
    JOINT_VEL_LIMIT,
    clamp_joint_limits,
    forward_kinematics,
    forward_kinematics_chain,
    rotation_matrix_to_rpy,
    rpy_to_rotation_matrix,
    solve_ik_dls,
)
from simeval_robo.core.types import (
    AgentObservation,
    ControlAction,
    ControlMode,
    GroundTruthState,
    ScenarioConfig,
)


def _point_in_aabb(point, center, size, margin=0.0):
    """判断三维点是否落入带安全裕度 margin 的轴对齐包围盒（AABB）内。"""
    half = np.asarray(size, dtype=float) * 0.5 + margin
    c = np.asarray(center, dtype=float)
    return bool(np.all(np.abs(point - c) <= half))


class KinematicLocalBackend(SimBackend):
    """纯 Python 实现的 6-DoF 本地仿真后端。"""

    name = "kinematic_local"

    def __init__(self):
        self._scenario = None
        self._rng = np.random.default_rng(42)
        self._q = HOME_JOINTS.copy()
        self._qd = np.zeros(6, dtype=float)
        self._gripper = 1.0
        self._object_pos = np.array([0.48, -0.18, 0.025], dtype=float)
        self._object_vel = np.zeros(3, dtype=float)
        self._goal_pos = np.array([0.48, 0.18, 0.025], dtype=float)
        self._is_grasped = False
        self._grasp_offset = np.zeros(3, dtype=float)
        self._sim_time_s = 0.0
        self._seq_id = 0
        self._action_queue = deque()
        self._last_collision_events = []
        self._last_limit_violated = False
        self._last_ik_residual = 0.0
        self._last_slip_dist = 0.0

    def reset(self, scenario):
        """按随机种子初始化机械臂姿态、目标物随机扰动与动作延迟队列。"""
        self._scenario = scenario
        self._rng = np.random.default_rng(scenario.seed)
        self._q = HOME_JOINTS.copy()
        self._qd = np.zeros(6, dtype=float)
        self._gripper = 1.0

        # 在 XY 平面施加域随机化初始位置抖动，Z 轴保证物体不穿透桌面
        jitter = np.zeros(3, dtype=float)
        if scenario.pos_jitter_m > 0.0:
            jitter[:2] = self._rng.uniform(-scenario.pos_jitter_m, scenario.pos_jitter_m, size=2)

        self._object_pos = np.asarray(scenario.object_init_pos, dtype=float) + jitter
        self._object_pos[2] = max(self._object_pos[2], scenario.object_size * 0.5)
        self._object_vel = np.zeros(3, dtype=float)
        self._goal_pos = np.asarray(scenario.goal_pos, dtype=float)
        self._is_grasped = False
        self._grasp_offset = np.zeros(3, dtype=float)
        self._sim_time_s = 0.0
        self._seq_id = 0
        self._action_queue.clear()

        # 若配置了控制延迟，预先在队列中填充保持原位的占位指令
        for _ in range(max(0, scenario.action_delay_steps)):
            self._action_queue.append(
                ControlAction(
                    seq_id=0,
                    mode=ControlMode.JOINT_POSITION,
                    target_joints=self._q.tolist(),
                    gripper_target=1.0,
                )
            )

        self._last_collision_events = []
        self._last_limit_violated = False
        self._last_ik_residual = 0.0
        self._last_slip_dist = 0.0
        return self.get_observation()

    def step(self, action):
        """推进一个控制周期（内部按 dt_ctrl / dt_sim 细分物理子步）。"""
        if self._scenario is None:
            raise RuntimeError("调用 step() 前必须先调用 reset()")

        # 通过先进先出队列模拟端侧控制指令延迟
        self._action_queue.append(action)
        effective_action = self._action_queue.popleft()

        # 将控制指令解析为目标关节角（关节空间直接截断，末端位姿先求 DLS-IK）
        ik_residual = 0.0
        limit_violated = False
        if effective_action.mode == ControlMode.JOINT_POSITION and effective_action.target_joints is not None:
            q_target, limit_violated = clamp_joint_limits(effective_action.target_joints)
        elif effective_action.target_eef_pos is not None:
            t_rot = None
            if effective_action.target_eef_rpy is not None:
                t_rot = rpy_to_rotation_matrix(effective_action.target_eef_rpy)
            q_solved, ik_residual, _ = solve_ik_dls(
                effective_action.target_eef_pos,
                target_rot=t_rot,
                q_init=self._q,
            )
            q_target, limit_violated = clamp_joint_limits(q_solved)
        else:
            q_target = self._q.copy()

        self._last_ik_residual = ik_residual
        self._last_limit_violated = limit_violated

        substeps = max(1, int(round(self._scenario.dt_ctrl / self._scenario.dt_sim)))
        dt = self._scenario.dt_ctrl / substeps
        collisions = []
        slip_dist = 0.0

        for _ in range(substeps):
            prev_eef_pos, _ = forward_kinematics(self._q)

            # 一阶阻尼伺服跟踪目标关节角，并受 URDF 最大关节速度约束
            desired_qd = (q_target - self._q) / max(dt, 1e-4) * 0.45
            self._qd = np.clip(desired_qd, -JOINT_VEL_LIMIT, JOINT_VEL_LIMIT)
            self._q, sub_violated = clamp_joint_limits(self._q + self._qd * dt)
            if sub_violated:
                self._last_limit_violated = True

            # 平滑驱动夹爪开合
            g_delta = np.clip(effective_action.gripper_target - self._gripper, -4.0 * dt, 4.0 * dt)
            self._gripper = float(np.clip(self._gripper + g_delta, 0.0, 1.0))

            cur_tf, link_pts = forward_kinematics_chain(self._q)
            cur_eef_pos = cur_tf[:3, 3]
            eef_vel = (cur_eef_pos - prev_eef_pos) / max(dt, 1e-4)

            # 检测桌面碰撞以及末端、手臂关键连杆与已抓取物体对障碍物的碰撞
            if cur_eef_pos[2] < 0.008:
                collisions.append("eef_table_collision")
            for obs in self._scenario.obstacles:
                if _point_in_aabb(cur_eef_pos, obs.center, obs.size, margin=0.025):
                    collisions.append(f"eef_obstacle_{obs.name}")
                for idx in (3, 4, 5):
                    if _point_in_aabb(link_pts[idx], obs.center, obs.size, margin=0.03):
                        collisions.append(f"arm_obstacle_{obs.name}")
                if self._is_grasped and _point_in_aabb(
                    self._object_pos, obs.center, obs.size, margin=self._scenario.object_size * 0.5
                ):
                    collisions.append(f"object_obstacle_{obs.name}")

            # 夹爪抓取吸附、高速滑移掉落与自由落体动力学
            obj_half = self._scenario.object_size * 0.5
            dist_eef_obj = float(np.linalg.norm(cur_eef_pos - self._object_pos))
            if not self._is_grasped:
                if self._gripper < 0.35 and dist_eef_obj < (obj_half + 0.032):
                    self._is_grasped = True
                    self._grasp_offset = self._object_pos - cur_eef_pos
                    self._object_vel = np.zeros(3, dtype=float)
            else:
                if self._gripper > 0.55:
                    self._is_grasped = False
                    self._object_vel = eef_vel * 0.35
                else:
                    # 搬运速度过高时产生滑移，超过抓持阈值则发生掉落
                    speed = float(np.linalg.norm(eef_vel))
                    if speed > 1.25:
                        slip_step = 0.0025 * (speed - 1.25)
                        self._grasp_offset[2] -= slip_step
                        slip_dist += slip_step
                        if np.linalg.norm(self._grasp_offset) > (obj_half + 0.045):
                            self._is_grasped = False
                            self._object_vel = eef_vel * 0.4
                    if self._is_grasped:
                        self._object_pos = cur_eef_pos + self._grasp_offset
                        self._object_vel = eef_vel.copy()

            if not self._is_grasped:
                # 物体悬空时受重力下落，触桌后由桌面阻尼静止
                if self._object_pos[2] > obj_half + 1e-4 or self._object_vel[2] > 0.0:
                    self._object_vel[2] -= 9.81 * dt
                    self._object_pos += self._object_vel * dt
                    if self._object_pos[2] <= obj_half:
                        self._object_pos[2] = obj_half
                        self._object_vel = np.zeros(3, dtype=float)
                else:
                    self._object_pos[2] = obj_half
                    self._object_vel *= 0.5

            self._sim_time_s += dt

        self._seq_id += 1
        self._last_collision_events = sorted(set(collisions))
        self._last_slip_dist = slip_dist
        return self.get_observation()

    def get_observation(self):
        """生成带高斯感知噪声与模拟俯视相机投影坐标的算法观测帧。"""
        if self._scenario is None:
            raise RuntimeError("后端尚未初始化，请先调用 reset()")

        eef_pos, eef_rot = forward_kinematics(self._q)
        eef_rpy = rotation_matrix_to_rpy(eef_rot)

        noise = self._rng.normal(0.0, self._scenario.perception_noise_std_m, size=3)
        detected_obj = (self._object_pos + noise).tolist()
        detected_obj[2] = max(0.005, detected_obj[2])

        obstacles_obs = []
        for obs in self._scenario.obstacles:
            obstacles_obs.append(
                {"name": obs.name, "center": list(obs.center), "size": list(obs.size)}
            )

        # 模拟俯视相机（640x480，焦距 550px，安装高度 z=1.15m）的目标像素投影
        cam_z = 1.15
        rel_z = max(0.1, cam_z - float(self._object_pos[2]))
        u = int(np.clip(320 + (detected_obj[1] / rel_z) * 550.0, 0, 639))
        v = int(np.clip(240 - ((detected_obj[0] - 0.50) / rel_z) * 550.0, 0, 479))

        return AgentObservation(
            seq_id=self._seq_id,
            sim_time_s=round(self._sim_time_s, 6),
            joint_positions=self._q.tolist(),
            joint_velocities=self._qd.tolist(),
            gripper_opening=self._gripper,
            eef_pos=eef_pos.tolist(),
            eef_rpy=eef_rpy,
            detected_object_pos=detected_obj,
            goal_pos=self._goal_pos.tolist(),
            obstacles=obstacles_obs,
            instruction=self._scenario.instruction,
            rgb_summary={
                "camera_id": "OverheadRGBDCamera",
                "resolution": [640, 480],
                "target_pixel_uv": [u, v],
                "is_occluded": bool(np.linalg.norm(eef_pos[:2] - self._object_pos[:2]) < 0.03),
            },
        )

    def get_ground_truth(self):
        """返回无噪声的物理真值，供指标计算和失败归因使用。"""
        eef_pos, eef_rot = forward_kinematics(self._q)
        return GroundTruthState(
            sim_time_s=round(self._sim_time_s, 6),
            joint_positions=self._q.tolist(),
            joint_velocities=self._qd.tolist(),
            eef_pos=eef_pos.tolist(),
            eef_rpy=rotation_matrix_to_rpy(eef_rot),
            gripper_opening=self._gripper,
            object_pos=self._object_pos.tolist(),
            goal_pos=self._goal_pos.tolist(),
            is_grasped=self._is_grasped,
            collision_events=list(self._last_collision_events),
            joint_limit_violated=self._last_limit_violated,
            ik_residual_m=self._last_ik_residual,
            slip_distance_m=self._last_slip_dist,
        )

    def export_snapshot(self):
        """导出完整内部状态（含 RNG 状态与延迟队列），确保断点回放逐帧确定性一致。"""
        return {
            "backend": self.name,
            "scenario": self._scenario.to_dict(),
            "rng_state": copy.deepcopy(self._rng.bit_generator.state),
            "q": self._q.tolist(),
            "qd": self._qd.tolist(),
            "gripper": self._gripper,
            "object_pos": self._object_pos.tolist(),
            "object_vel": self._object_vel.tolist(),
            "goal_pos": self._goal_pos.tolist(),
            "is_grasped": self._is_grasped,
            "grasp_offset": self._grasp_offset.tolist(),
            "sim_time_s": self._sim_time_s,
            "seq_id": self._seq_id,
            "action_queue": [a.to_dict() for a in self._action_queue],
        }

    def restore_snapshot(self, snapshot):
        """从快照完整恢复物理与随机数状态。"""
        raw_sc = snapshot["scenario"]
        self._scenario = raw_sc if isinstance(raw_sc, ScenarioConfig) else ScenarioConfig.from_dict(raw_sc)
        self._rng = np.random.default_rng()
        self._rng.bit_generator.state = copy.deepcopy(snapshot["rng_state"])
        self._q = np.asarray(snapshot["q"], dtype=float)
        self._qd = np.asarray(snapshot["qd"], dtype=float)
        self._gripper = float(snapshot["gripper"])
        self._object_pos = np.asarray(snapshot["object_pos"], dtype=float)
        self._object_vel = np.asarray(snapshot["object_vel"], dtype=float)
        self._goal_pos = np.asarray(snapshot["goal_pos"], dtype=float)
        self._is_grasped = bool(snapshot["is_grasped"])
        self._grasp_offset = np.asarray(snapshot["grasp_offset"], dtype=float)
        self._sim_time_s = float(snapshot["sim_time_s"])
        self._seq_id = int(snapshot["seq_id"])
        self._action_queue = deque(ControlAction.from_dict(a) for a in snapshot["action_queue"])
        self._last_collision_events = []
        self._last_limit_violated = False
        self._last_ik_residual = 0.0
        self._last_slip_dist = 0.0
        return self.get_observation()
