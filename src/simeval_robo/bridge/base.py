"""Base contracts for non-invasive algorithm policies and communication bridges."""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np

from simeval_robo.backends.base import SimBackend
from simeval_robo.core.types import (
    AgentObservation,
    ControlAction,
    EpisodeTrajectory,
    GroundTruthState,
    ScenarioConfig,
)


class AgentPolicy(ABC):
    """Pure algorithm interface (Algorithm Under Test).

    Policies only ever see serialized AgentObservation messages and emit ControlAction
    commands; they never import or reference SimBackend directly.
    """

    name: str = "unnamed_policy"

    def reset(self, instruction: str = "") -> None:
        """Reset internal algorithm state at the start of an episode."""
        return None

    @abstractmethod
    def act(self, obs: AgentObservation) -> ControlAction:
        """Compute one control action from the current sensor observation."""


class AlgorithmBridge(ABC):
    """Decoupled bridge driving closed-loop interaction between SimBackend and an external policy."""

    @abstractmethod
    def run_episode(
        self,
        backend: SimBackend,
        scenario: ScenarioConfig,
        policy: AgentPolicy,
        record_snapshots: bool = True,
    ) -> EpisodeTrajectory:
        """Execute a full closed-loop episode and return the recorded trajectory."""


def check_episode_completion(
    gt: GroundTruthState,
    scenario: ScenarioConfig,
    stable_counter: int,
    required_stable_steps: int = 8,
) -> tuple[bool, int, str]:
    """Check whether object has reached goal and remained stably released."""
    dist_goal = float(np.linalg.norm(np.asarray(gt.object_pos) - np.asarray(gt.goal_pos)))
    if (not gt.is_grasped) and dist_goal <= scenario.goal_tolerance_m and gt.gripper_opening > 0.5:
        stable_counter += 1
        if stable_counter >= required_stable_steps:
            return True, stable_counter, "goal_reached_stable"
    else:
        stable_counter = 0
    return False, stable_counter, "running"
