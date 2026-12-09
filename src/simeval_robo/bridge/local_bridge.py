"""In-process non-invasive bridge with strict serialization isolation and timing checks."""

from __future__ import annotations

import time
from typing import Optional

from simeval_robo.backends.base import SimBackend
from simeval_robo.bridge.base import (
    AgentPolicy,
    AlgorithmBridge,
    check_episode_completion,
)
from simeval_robo.core.types import (
    AgentObservation,
    ControlAction,
    ControlMode,
    EpisodeTrajectory,
    ScenarioConfig,
    StepRecord,
    SyncMode,
)


class LocalNonInvasiveBridge(AlgorithmBridge):
    """Simulates decoupled wire-level interaction via strict JSON-dict round-trip isolation."""

    def __init__(self, control_timeout_ms: float = 100.0) -> None:
        self.control_timeout_ms = control_timeout_ms

    def run_episode(
        self,
        backend: SimBackend,
        scenario: ScenarioConfig,
        policy: AgentPolicy,
        record_snapshots: bool = True,
    ) -> EpisodeTrajectory:
        obs = backend.reset(scenario)
        policy.reset(scenario.instruction)

        trajectory = EpisodeTrajectory(
            scenario=scenario,
            backend_name=backend.name,
            policy_name=policy.name,
        )

        stable_counter = 0
        last_action: Optional[ControlAction] = None

        for step_idx in range(scenario.max_episode_steps):
            # Enforce strict non-invasive boundary by deep-serializing the observation
            isolated_obs = AgentObservation.from_dict(obs.to_dict())

            t0 = time.perf_counter_ns()
            raw_action = policy.act(isolated_obs)
            t1 = time.perf_counter_ns()
            latency_ms = (t1 - t0) / 1e6

            # Enforce wire round-trip on action as well
            action = ControlAction.from_dict(raw_action.to_dict())

            # In ASYNC_REALTIME mode, hold previous action if policy exceeds control budget
            if (
                scenario.sync_mode == SyncMode.ASYNC_REALTIME
                and latency_ms > self.control_timeout_ms
                and last_action is not None
            ):
                action = ControlAction(
                    seq_id=obs.seq_id,
                    mode=last_action.mode,
                    target_joints=last_action.target_joints,
                    target_eef_pos=last_action.target_eef_pos,
                    target_eef_rpy=last_action.target_eef_rpy,
                    gripper_target=last_action.gripper_target,
                    client_timestamp_ns=t1,
                )
            else:
                last_action = action

            snapshot = backend.export_snapshot() if record_snapshots else None
            next_obs = backend.step(action)
            gt = backend.get_ground_truth()

            trajectory.records.append(
                StepRecord(
                    step_idx=step_idx,
                    observation=isolated_obs,
                    action=action,
                    ground_truth=gt,
                    control_latency_ms=round(latency_ms, 4),
                    snapshot=snapshot,
                )
            )

            done, stable_counter, reason = check_episode_completion(gt, scenario, stable_counter)
            if done:
                trajectory.terminated_reason = reason
                trajectory.task_success = True
                break

            obs = next_obs
        else:
            trajectory.terminated_reason = "max_steps"
            trajectory.task_success = False

        return trajectory
