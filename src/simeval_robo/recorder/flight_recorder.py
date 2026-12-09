"""Deterministic flight recorder and failure-frame scenario replay utilities."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, Optional

from simeval_robo.backends.base import SimBackend
from simeval_robo.bridge.base import AgentPolicy, check_episode_completion
from simeval_robo.core.types import (
    AgentObservation,
    ControlAction,
    EpisodeTrajectory,
    GroundTruthState,
    ObstacleSpec,
    ScenarioConfig,
    StepRecord,
    SyncMode,
)


def _numpy_safe_default(obj: Any) -> Any:
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_trajectory(trajectory: EpisodeTrajectory, output_path: str | Path) -> Path:
    """Persist an episode trajectory (including snapshots) to JSON for deterministic replay."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "scenario": asdict(trajectory.scenario),
        "backend_name": trajectory.backend_name,
        "policy_name": trajectory.policy_name,
        "terminated_reason": trajectory.terminated_reason,
        "task_success": trajectory.task_success,
        "records": [
            {
                "step_idx": r.step_idx,
                "observation": r.observation.to_dict(),
                "action": r.action.to_dict(),
                "ground_truth": asdict(r.ground_truth),
                "control_latency_ms": r.control_latency_ms,
                "snapshot": _serialize_snapshot(r.snapshot) if r.snapshot is not None else None,
            }
            for r in trajectory.records
        ],
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=_numpy_safe_default)
    return path


def _serialize_snapshot(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(snapshot)
    if "scenario" in out and isinstance(out["scenario"], ScenarioConfig):
        out["scenario"] = asdict(out["scenario"])
    return out


def _deserialize_scenario(raw: Dict[str, Any]) -> ScenarioConfig:
    obstacles = [
        ObstacleSpec(
            name=str(o["name"]),
            center=tuple(float(v) for v in o["center"]),  # type: ignore[arg-type]
            size=tuple(float(v) for v in o["size"]),      # type: ignore[arg-type]
        )
        for o in raw.get("obstacles", [])
    ]
    return ScenarioConfig(
        name=str(raw["name"]),
        instruction=str(raw["instruction"]),
        seed=int(raw["seed"]),
        object_init_pos=tuple(float(v) for v in raw["object_init_pos"]),  # type: ignore[arg-type]
        object_size=float(raw["object_size"]),
        goal_pos=tuple(float(v) for v in raw["goal_pos"]),  # type: ignore[arg-type]
        goal_tolerance_m=float(raw["goal_tolerance_m"]),
        obstacles=obstacles,
        perception_noise_std_m=float(raw["perception_noise_std_m"]),
        action_delay_steps=int(raw["action_delay_steps"]),
        pos_jitter_m=float(raw.get("pos_jitter_m", 0.0)),
        dt_sim=float(raw["dt_sim"]),
        dt_ctrl=float(raw["dt_ctrl"]),
        max_episode_steps=int(raw["max_episode_steps"]),
        sync_mode=SyncMode(str(raw["sync_mode"])),
    )


def load_trajectory(input_path: str | Path) -> EpisodeTrajectory:
    """Reload a saved EpisodeTrajectory from JSON."""
    with Path(input_path).open("r", encoding="utf-8") as f:
        raw = json.load(f)

    scenario = _deserialize_scenario(raw["scenario"])
    records = []
    for item in raw["records"]:
        snap = item.get("snapshot")
        if snap is not None and isinstance(snap.get("scenario"), dict):
            snap["scenario"] = _deserialize_scenario(snap["scenario"])
        records.append(
            StepRecord(
                step_idx=int(item["step_idx"]),
                observation=AgentObservation.from_dict(item["observation"]),
                action=ControlAction.from_dict(item["action"]),
                ground_truth=GroundTruthState(**item["ground_truth"]),
                control_latency_ms=float(item["control_latency_ms"]),
                snapshot=snap,
            )
        )
    return EpisodeTrajectory(
        scenario=scenario,
        backend_name=str(raw["backend_name"]),
        policy_name=str(raw["policy_name"]),
        records=records,
        terminated_reason=str(raw["terminated_reason"]),
        task_success=bool(raw["task_success"]),
    )


def replay_from_step(
    backend: SimBackend,
    trajectory: EpisodeTrajectory,
    start_step: int,
    override_policy: Optional[AgentPolicy] = None,
) -> EpisodeTrajectory:
    """Deterministically reproduce an episode from a recorded snapshot step.

    If override_policy is None, replays the exact recorded ControlActions (bug reproduction).
    If override_policy is provided, lets a fixed/new policy take over from start_step!
    """
    if start_step < 0 or start_step >= len(trajectory.records):
        raise IndexError(f"start_step {start_step} out of range [0, {len(trajectory.records) - 1}]")
    snap = trajectory.records[start_step].snapshot
    if snap is None:
        raise ValueError(f"Step {start_step} has no recorded snapshot.")

    obs = backend.restore_snapshot(snap)
    if override_policy is not None:
        override_policy.reset(trajectory.scenario.instruction)

    replayed = EpisodeTrajectory(
        scenario=trajectory.scenario,
        backend_name=backend.name,
        policy_name=override_policy.name if override_policy else f"{trajectory.policy_name}_replay",
    )
    stable_counter = 0

    for idx in range(start_step, trajectory.scenario.max_episode_steps):
        if override_policy is not None:
            action = override_policy.act(AgentObservation.from_dict(obs.to_dict()))
        elif idx < len(trajectory.records):
            action = trajectory.records[idx].action
        else:
            break

        next_obs = backend.step(action)
        gt = backend.get_ground_truth()
        replayed.records.append(
            StepRecord(
                step_idx=idx,
                observation=obs,
                action=action,
                ground_truth=gt,
                control_latency_ms=0.0,
                snapshot=None,
            )
        )
        done, stable_counter, reason = check_episode_completion(gt, trajectory.scenario, stable_counter)
        if done:
            replayed.terminated_reason = reason
            replayed.task_success = True
            break
        obs = next_obs
    else:
        replayed.terminated_reason = "max_steps"
        replayed.task_success = False

    return replayed
