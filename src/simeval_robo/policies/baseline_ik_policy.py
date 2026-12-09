"""Baseline non-invasive Pick & Place policy using EMA perception filtering & smooth waypoint interpolation."""

from __future__ import annotations

from typing import Optional
import numpy as np

from simeval_robo.bridge.base import AgentPolicy
from simeval_robo.core.types import AgentObservation, ControlAction, ControlMode


class BaselineIKPickPlacePolicy(AgentPolicy):
    """Decoupled state-machine controller interacting strictly via AgentObservation -> ControlAction."""

    name = "baseline_ik_pick_place"

    def __init__(self, max_step_m: float = 0.025, ema_alpha: float = 0.35) -> None:
        self.max_step_m = max_step_m
        self.ema_alpha = ema_alpha
        self._phase = "APPROACH_HOVER"
        self._phase_ticks = 0
        self._obj_ema: Optional[np.ndarray] = None

    def reset(self, instruction: str = "") -> None:
        self._phase = "APPROACH_HOVER"
        self._phase_ticks = 0
        self._obj_ema = None

    def _compute_safe_clearance_z(self, obs: AgentObservation) -> float:
        base_z = 0.22
        for item in obs.obstacles:
            cz = float(item["center"][2])
            sz = float(item["size"][2])
            top_z = cz + sz * 0.5
            base_z = max(base_z, top_z + 0.10)
        return base_z

    def _step_toward(self, cur: np.ndarray, target: np.ndarray, max_step: float) -> np.ndarray:
        delta = target - cur
        dist = float(np.linalg.norm(delta))
        if dist <= max_step or dist < 1e-6:
            return target.copy()
        return cur + delta * (max_step / dist)

    def act(self, obs: AgentObservation) -> ControlAction:
        eef = np.asarray(obs.eef_pos, dtype=float)
        raw_obj = np.asarray(obs.detected_object_pos, dtype=float)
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

        if self._phase == "APPROACH_HOVER":
            waypoint = np.array([obj[0], obj[1], safe_z], dtype=float)
            gripper_target = 1.0
            if np.linalg.norm(eef[:2] - waypoint[:2]) < 0.025 and abs(eef[2] - safe_z) < 0.03:
                self._phase = "DESCEND_GRASP"
                self._phase_ticks = 0

        elif self._phase == "DESCEND_GRASP":
            waypoint = np.array([obj[0], obj[1], max(0.022, obj[2] + 0.003)], dtype=float)
            gripper_target = 1.0
            if np.linalg.norm(eef - waypoint) < 0.015 or self._phase_ticks > 35:
                self._phase = "CLOSE_GRIPPER"
                self._phase_ticks = 0

        elif self._phase == "CLOSE_GRIPPER":
            waypoint = np.array([obj[0], obj[1], max(0.022, obj[2] + 0.003)], dtype=float)
            gripper_target = 0.0
            if obs.gripper_opening < 0.15 or self._phase_ticks >= 8:
                self._phase = "LIFT_CLEAR"
                self._phase_ticks = 0

        elif self._phase == "LIFT_CLEAR":
            waypoint = np.array([eef[0], eef[1], safe_z], dtype=float)
            gripper_target = 0.0
            if abs(eef[2] - safe_z) < 0.025:
                self._phase = "TRANSFER_ABOVE_GOAL"
                self._phase_ticks = 0

        elif self._phase == "TRANSFER_ABOVE_GOAL":
            waypoint = np.array([goal[0], goal[1], safe_z], dtype=float)
            gripper_target = 0.0
            if np.linalg.norm(eef[:2] - goal[:2]) < 0.025:
                self._phase = "DESCEND_PLACE"
                self._phase_ticks = 0

        elif self._phase == "DESCEND_PLACE":
            waypoint = np.array([goal[0], goal[1], goal[2] + 0.012], dtype=float)
            gripper_target = 0.0
            if np.linalg.norm(eef - waypoint) < 0.018 or self._phase_ticks > 35:
                self._phase = "OPEN_GRIPPER"
                self._phase_ticks = 0

        elif self._phase == "OPEN_GRIPPER":
            waypoint = np.array([goal[0], goal[1], goal[2] + 0.018], dtype=float)
            gripper_target = 1.0
            if obs.gripper_opening > 0.85 or self._phase_ticks >= 8:
                self._phase = "RETREAT"
                self._phase_ticks = 0

        else:  # RETREAT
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
