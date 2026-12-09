"""Simulation backend registry and factory."""

from __future__ import annotations

from simeval_robo.backends.base import SimBackend
from simeval_robo.backends.isaac_sim_backend import IsaacSimBackend
from simeval_robo.backends.kinematic_local import KinematicLocalBackend


def create_backend(name: str = "kinematic_local", **kwargs) -> SimBackend:
    key = name.strip().lower()
    if key in ("kinematic_local", "local", "mock"):
        return KinematicLocalBackend()
    if key in ("isaac_sim", "isaac"):
        return IsaacSimBackend(**kwargs)
    raise ValueError(f"Unknown simulation backend: {name!r}")


__all__ = ["SimBackend", "KinematicLocalBackend", "IsaacSimBackend", "create_backend"]
