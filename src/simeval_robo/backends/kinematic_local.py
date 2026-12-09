"""Lightweight 6-DoF kinematic & rigid-body local simulation backend.

Provides deterministic physics stepping, URDF-matched FK/IK, AABB collision detection,
grasp/slip mechanics, synthetic RGB-D perception noise, and full snapshot replay without
requiring an NVIDIA GPU or Isaac Sim container.
"""

from __future__ import annotations

from collections import deque
import copy
from typing import Any, Deque, Dict, List, Optional, Tuple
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
    ObstacleSpec,
    ScenarioConfig,
)


def _point_in_aabb(point: np.ndarray, center: Tuple[float, float, float], size: Tuple[float, float, float], margin: float = 0.0) -> bool:
    half = np.asarray(size, dtype=float) * 0.5 + margin
    c = np.asarray(center, dtype=float)
    return bool(np.all(np.abs(point - c) <= half))


class KinematicLocalBackend(SimBackend):
    """Pure-Python 6-DoF local simulation backend implementing the full SimBackend contract."""

    name = "kinematic_local"

    def __init__(self) -> None:
        self._scenario: Optional[ScenarioConfig] = None
        self._rng: np.random.Generator = np.random.default_rng(42)
        self._q: np.ndarray = HOME_JOINTS.copy()
        self._qd: np.ndarray = np.zeros(6, dtype=float)
        self._gripper: float = 1.0
        self._object_pos: np.ndarray = np.array([0.48, -0.18, 0.025], dtype=float)
        self._object_vel: np.ndarray = np.zeros(3, dtype=float)
        self._goal_pos: np.ndarray = np.array([0.48, 0.18, 0.025], dtype=float)
        self._is_grasped: bool = False
        self._grasp_offset: np.ndarray = np.zeros(3, dtype=float)
        self._sim_time_s: float = 0.0
        self._seq_id: int = 0
        self._action_queue: Deque[ControlAction] = deque()
        self._last_collision_events: List[str] = []
        self._last_limit_violated: bool = False
        self._last_ik_residual: float = 0.0
        self._last_slip_dist: float = 0.0

    def reset(self, scenario: ScenarioConfig) -> AgentObservation:
        self._scenario = scenario
        self._rng = np.random.default_rng(scenario.seed)
        self._q = HOME_JOINTS.copy()
        self._qd = np.zeros(6, dtype=float)
        self._gripper = 1.0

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

        # Pre-fill action delay buffer with hold actions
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

    def step(self, action: ControlAction) -> AgentObservation:
        if self._scenario is None:
            raise RuntimeError("Backend must be reset() before step()")

        self._action_queue.append(action)
        effective_action = self._action_queue.popleft()

        # Resolve target joint angles
        ik_residual = 0.0
        limit_violated = False
        if effective_action.mode == ControlMode.JOINT_POSITION and effective_action.target_joints is not None:
            q_target, limit_violated = clamp_joint_limits(effective_action.target_joints)
        elif effective_action.target_eef_pos is not None:
            t_rot = (
                rpy_to_rotation_matrix(effective_action.target_eef_rpy)
                if effective_action.target_eef_rpy is not None
                else None
            )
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
        collisions: List[str] = []
        slip_dist = 0.0

        for _ in range(substeps):
            prev_eef_pos, _ = forward_kinematics(self._q)
            # First-order critically damped servo joint tracking with velocity limit
            desired_qd = (q_target - self._q) / max(dt, 1e-4) * 0.45
            desired_qd = np.clip(desired_qd, -JOINT_VEL_LIMIT, JOINT_VEL_LIMIT)
            self._qd = desired_qd
            self._q, sub_violated = clamp_joint_limits(self._q + self._qd * dt)
            if sub_violated:
                self._last_limit_violated = True

            # Smooth gripper actuation
            g_delta = np.clip(effective_action.gripper_target - self._gripper, -4.0 * dt, 4.0 * dt)
            self._gripper = float(np.clip(self._gripper + g_delta, 0.0, 1.0))

            cur_tf, link_pts = forward_kinematics_chain(self._q)
            cur_eef_pos = cur_tf[:3, 3]
            eef_vel = (cur_eef_pos - prev_eef_pos) / max(dt, 1e-4)

            # Check tabletop & obstacle collisions
            if cur_eef_pos[2] < 0.008:
                collisions.append("eef_table_collision")
            for obs in self._scenario.obstacles:
                if _point_in_aabb(cur_eef_pos, obs.center, obs.size, margin=0.025):
                    collisions.append(f"eef_obstacle_{obs.name}")
                # Check forearm / wrist midpoints against obstacle
                for idx in (3, 4, 5):
                    if _point_in_aabb(link_pts[idx], obs.center, obs.size, margin=0.03):
                        collisions.append(f"arm_obstacle_{obs.name}")
                if self._is_grasped and _point_in_aabb(
                    self._object_pos, obs.center, obs.size, margin=self._scenario.object_size * 0.5
                ):
                    collisions.append(f"object_obstacle_{obs.name}")

            # Grasp and rigid-body object dynamics
            obj_half = self._scenario.object_size * 0.5
            dist_eef_obj = float(np.linalg.norm(cur_eef_pos - self._object_pos))
            if not self._is_grasped:
                # Attach if gripper closed near object center
                if self._gripper < 0.35 and dist_eef_obj < (obj_half + 0.032):
                    self._is_grasped = True
                    self._grasp_offset = self._object_pos - cur_eef_pos
                    self._object_vel = np.zeros(3, dtype=float)
            else:
                if self._gripper > 0.55:
                    self._is_grasped = False
                    self._object_vel = eef_vel * 0.35
                else:
                    # Slight dynamic slip if moving very fast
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
                # Gravity & tabletop contact damping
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

    def get_observation(self) -> AgentObservation:
        if self._scenario is None:
            raise RuntimeError("Backend not initialized")
        eef_pos, eef_rot = forward_kinematics(self._q)
        eef_rpy = rotation_matrix_to_rpy(eef_rot)

        noise = self._rng.normal(0.0, self._scenario.perception_noise_std_m, size=3)
        detected_obj = (self._object_pos + noise).tolist()
        detected_obj[2] = max(0.005, detected_obj[2])

        obstacles_obs = [
            {"name": obs.name, "center": list(obs.center), "size": list(obs.size)}
            for obs in self._scenario.obstacles
        ]

        # Overhead camera synthetic pixel projection (640x480, focal=550px at z=1.15m)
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

    def get_ground_truth(self) -> GroundTruthState:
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

    def export_snapshot(self) -> Dict[str, Any]:
        return {
            "backend": self.name,
            "scenario": copy.deepcopy(self._scenario),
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

    def restore_snapshot(self, snapshot: Dict[str, Any]) -> AgentObservation:
        self._scenario = copy.deepcopy(snapshot["scenario"])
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
