"""进程内轻量通信桥：支持确定性锁步（LOCKSTEP）与异步超时保持（ASYNC_REALTIME）。"""

import time

from simeval_robo.bridge.base import AlgorithmBridge, check_episode_completion
from simeval_robo.core.types import ControlAction, EpisodeTrajectory, StepRecord, SyncMode


class LocalNonInvasiveBridge(AlgorithmBridge):
    """本地进程内通信桥，适合单元测试与快速批量回归。"""

    def __init__(self, control_timeout_ms=100.0):
        self.control_timeout_ms = control_timeout_ms

    def run_episode(self, backend, scenario, policy, record_snapshots=True):
        """驱动一次完整闭环仿真，记录每步观测、动作、真值、控制耗时与可选快照。"""
        obs = backend.reset(scenario)
        policy.reset(scenario.instruction)

        trajectory = EpisodeTrajectory(
            scenario=scenario,
            backend_name=backend.name,
            policy_name=policy.name,
        )

        stable_counter = 0
        last_action = None

        for step_idx in range(scenario.max_episode_steps):
            t0 = time.perf_counter_ns()
            action = policy.act(obs)
            t1 = time.perf_counter_ns()
            latency_ms = (t1 - t0) / 1e6

            # 异步实时模式下，若算法响应超出控制周期预算，则零阶保持（ZOH）上一帧指令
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
                    observation=obs,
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

        if not trajectory.task_success:
            trajectory.terminated_reason = "max_steps"

        return trajectory
