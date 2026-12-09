"""Intentionally flawed policies used to validate failure attribution and regression testing."""

from __future__ import annotations

import numpy as np

from simeval_robo.bridge.base import AgentPolicy
from simeval_robo.core.types import AgentObservation, ControlAction, ControlMode


class FlawedPrematureGraspPolicy(AgentPolicy):
    """Closes gripper prematurely before descending and ignores obstacle clearance."""

    name = "flawed_premature_grasp"

    def act(self, obs: AgentObservation) -> ControlAction:
        obj = np.asarray(obs.detected_object_pos, dtype=float)
        goal = np.asarray(obs.goal_pos, dtype=float)
        # Moves directly at low height toward object while already commanding closed gripper
        target = np.array([obj[0], obj[1], obj[2] + 0.09], dtype=float)
        if np.linalg.norm(np.asarray(obs.eef_pos)[:2] - obj[:2]) < 0.08:
            target = np.array([goal[0], goal[1], goal[2] + 0.06], dtype=float)
        return ControlAction(
            seq_id=obs.seq_id,
            mode=ControlMode.EEF_POSE,
            target_eef_pos=target.tolist(),
            target_eef_rpy=[0.0, float(np.pi), 0.0],
            gripper_target=0.0,  # Premature close!
        )
