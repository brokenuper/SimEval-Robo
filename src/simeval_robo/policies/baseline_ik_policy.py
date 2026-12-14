"""基线非侵入式 Pick & Place 策略：基于 EMA 感知滤波与分阶段平滑路径点插值。"""

import numpy as np

from simeval_robo.bridge.base import AgentPolicy
from simeval_robo.core.types import ControlAction, ControlMode


class BaselineIKPickPlacePolicy(AgentPolicy):
    """标准 8 阶段状态机抓取策略，仅通过 AgentObservation -> ControlAction 与仿真交互。"""

    name = "baseline_ik_pick_place"

    def __init__(self, max_step_m=0.025, ema_alpha=0.35):
        self.max_step_m = max_step_m
        self.ema_alpha = ema_alpha
        self._phase = "APPROACH_HOVER"
        self._phase_ticks = 0
        self._obj_ema = None

    def reset(self, instruction=""):
        self._phase = "APPROACH_HOVER"
        self._phase_ticks = 0
        self._obj_ema = None

    def _compute_safe_clearance_z(self, obs):
        """根据场景障碍物最高点计算安全越障悬停高度。"""
        base_z = 0.22
        for item in obs.obstacles:
            top_z = item["center"][2] + item["size"][2] * 0.5
            base_z = max(base_z, top_z + 0.10)
        return base_z

    def _step_toward(self, cur, target, max_step):
        """限制单步末端位移步长，使轨迹平滑可控。"""
        delta = target - cur
        dist = float(np.linalg.norm(delta))
        if dist <= max_step or dist < 1e-6:
            return target.copy()
        return cur + delta * (max_step / dist)

    def act(self, obs):
        """按当前阶段生成下一步末端目标位姿与夹爪指令。"""
        eef = np.asarray(obs.eef_pos, dtype=float)
        raw_obj = np.asarray(obs.detected_object_pos, dtype=float)

        # 使用指数滑动平均（EMA）平滑目标物感知噪声
        if self._obj_ema is None:
            self._obj_ema = raw_obj.copy()
        else:
            self._obj_ema = self.ema_alpha * raw_obj + (1.0 - self.ema_alpha) * self._obj_ema

        obj = self._obj_ema
        goal = np.asarray(obs.goal_pos, dtype=float)
        safe_z = self._compute_safe_clearance_z(obs)
        self._phase_ticks += 1

        gripper_target = 1.0
        waypoint = eef.copy()

        # 阶段 1：先移动到目标物正上方的安全高度悬停
        if self._phase == "APPROACH_HOVER":
            waypoint = np.array([obj[0], obj[1], safe_z], dtype=float)
            gripper_target = 1.0
            if np.linalg.norm(eef[:2] - waypoint[:2]) < 0.025 and abs(eef[2] - safe_z) < 0.03:
                self._phase = "DESCEND_GRASP"
                self._phase_ticks = 0

        # 阶段 2：垂直下探至抓取点
        elif self._phase == "DESCEND_GRASP":
            waypoint = np.array([obj[0], obj[1], max(0.022, obj[2] + 0.003)], dtype=float)
            gripper_target = 1.0
            if np.linalg.norm(eef - waypoint) < 0.015 or self._phase_ticks > 35:
                self._phase = "CLOSE_GRIPPER"
                self._phase_ticks = 0

        # 阶段 3：保持位置闭合夹爪抓取物体
        elif self._phase == "CLOSE_GRIPPER":
            waypoint = np.array([obj[0], obj[1], max(0.022, obj[2] + 0.003)], dtype=float)
            gripper_target = 0.0
            if obs.gripper_opening < 0.15 or self._phase_ticks >= 8:
                self._phase = "LIFT_CLEAR"
                self._phase_ticks = 0

        # 阶段 4：垂直抬升至安全越障高度
        elif self._phase == "LIFT_CLEAR":
            waypoint = np.array([eef[0], eef[1], safe_z], dtype=float)
            gripper_target = 0.0
            if abs(eef[2] - safe_z) < 0.025:
                self._phase = "TRANSFER_ABOVE_GOAL"
                self._phase_ticks = 0

        # 阶段 5：高位平移至目标放置区正上方
        elif self._phase == "TRANSFER_ABOVE_GOAL":
            waypoint = np.array([goal[0], goal[1], safe_z], dtype=float)
            gripper_target = 0.0
            if np.linalg.norm(eef[:2] - goal[:2]) < 0.025:
                self._phase = "DESCEND_PLACE"
                self._phase_ticks = 0

        # 阶段 6：下降至放置高度
        elif self._phase == "DESCEND_PLACE":
            waypoint = np.array([goal[0], goal[1], goal[2] + 0.012], dtype=float)
            gripper_target = 0.0
            if np.linalg.norm(eef - waypoint) < 0.018 or self._phase_ticks > 35:
                self._phase = "OPEN_GRIPPER"
                self._phase_ticks = 0

        # 阶段 7：张开夹爪释放物体
        elif self._phase == "OPEN_GRIPPER":
            waypoint = np.array([goal[0], goal[1], goal[2] + 0.018], dtype=float)
            gripper_target = 1.0
            if obs.gripper_opening > 0.85 or self._phase_ticks >= 8:
                self._phase = "RETREAT"
                self._phase_ticks = 0

        # 阶段 8：退回目标区上方安全高度，等待稳定判据通过
        else:
            waypoint = np.array([goal[0], goal[1], safe_z], dtype=float)
            gripper_target = 1.0

        next_eef = self._step_toward(eef, waypoint, self.max_step_m)
        return ControlAction(
            seq_id=obs.seq_id,
            mode=ControlMode.EEF_POSE,
            target_eef_pos=next_eef.tolist(),
            target_eef_rpy=[0.0, float(np.pi), 0.0],
            gripper_target=gripper_target,
        )
