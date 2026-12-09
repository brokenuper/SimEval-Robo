"""Abstract simulation backend contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from simeval_robo.core.types import (
    AgentObservation,
    ControlAction,
    GroundTruthState,
    ScenarioConfig,
)


class SimBackend(ABC):
    """Unified simulation backend contract implemented by IsaacSimBackend and KinematicLocalBackend."""

    name: str = "base"

    @abstractmethod
    def reset(self, scenario: ScenarioConfig) -> AgentObservation:
        """Initialize or reset the simulation scene with a deterministic ScenarioConfig."""

    @abstractmethod
    def step(self, action: ControlAction) -> AgentObservation:
        """Advance simulation by one control interval (multiple dt_sim physics substeps)."""

    @abstractmethod
    def get_observation(self) -> AgentObservation:
        """Return the latest sensor observation exposed to external algorithms."""

    @abstractmethod
    def get_ground_truth(self) -> GroundTruthState:
        """Return simulator ground truth for evaluation and recording (hidden from algorithms)."""

    @abstractmethod
    def export_snapshot(self) -> Dict[str, Any]:
        """Serialize complete internal physics state for deterministic scenario replay."""

    @abstractmethod
    def restore_snapshot(self, snapshot: Dict[str, Any]) -> AgentObservation:
        """Restore simulator state from a previously exported snapshot."""

    def close(self) -> None:
        """Release simulation resources."""
        return None
