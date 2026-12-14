"""飞行记录仪模块：负责全状态轨迹持久化与从任意失败帧确定性复现。"""

from dataclasses import asdict
import json
import os

from simeval_robo.bridge.base import check_episode_completion
from simeval_robo.core.types import (
    AgentObservation,
    ControlAction,
    EpisodeTrajectory,
    GroundTruthState,
    ScenarioConfig,
    StepRecord,
)


def _json_default(obj):
    """将 numpy 数组等对象转为原生列表，方便 JSON 序列化。"""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"无法序列化对象类型: {type(obj).__name__}")


def _serialize_snapshot(snapshot):
    """确保快照内的 ScenarioConfig 转为普通字典后再写入 JSON。"""
    out = dict(snapshot)
    if isinstance(out.get("scenario"), ScenarioConfig):
        out["scenario"] = out["scenario"].to_dict()
    return out


def save_trajectory(trajectory, output_path):
    """将整条评测轨迹（含每步状态快照）保存为 JSON 文件，返回保存路径。"""
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    records_payload = []
    for r in trajectory.records:
        records_payload.append(
            {
                "step_idx": r.step_idx,
                "observation": r.observation.to_dict(),
                "action": r.action.to_dict(),
                "ground_truth": asdict(r.ground_truth),
                "control_latency_ms": r.control_latency_ms,
                "snapshot": _serialize_snapshot(r.snapshot) if r.snapshot is not None else None,
            }
        )

    payload = {
        "scenario": trajectory.scenario.to_dict(),
        "backend_name": trajectory.backend_name,
        "policy_name": trajectory.policy_name,
        "terminated_reason": trajectory.terminated_reason,
        "task_success": trajectory.task_success,
        "records": records_payload,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=_json_default)
    return output_path


def load_trajectory(input_path):
    """从 JSON 文件还原 EpisodeTrajectory（含快照与场景配置）。"""
    with open(input_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    scenario = ScenarioConfig.from_dict(raw["scenario"])
    records = []
    for item in raw["records"]:
        snap = item.get("snapshot")
        if snap is not None and isinstance(snap.get("scenario"), dict):
            snap["scenario"] = ScenarioConfig.from_dict(snap["scenario"])
        records.append(
            StepRecord(
                step_idx=item["step_idx"],
                observation=AgentObservation.from_dict(item["observation"]),
                action=ControlAction.from_dict(item["action"]),
                ground_truth=GroundTruthState(**item["ground_truth"]),
                control_latency_ms=item["control_latency_ms"],
                snapshot=snap,
            )
        )

    return EpisodeTrajectory(
        scenario=scenario,
        backend_name=raw["backend_name"],
        policy_name=raw["policy_name"],
        records=records,
        terminated_reason=raw["terminated_reason"],
        task_success=raw["task_success"],
    )


def replay_from_step(backend, trajectory, start_step, override_policy=None):
    """从指定步数的快照精确复现后续过程。

    - override_policy 为 None：按原录像中的控制指令逐帧复现问题场景。
    - 传入 override_policy：允许修复后的新策略从 start_step 接管，验证修复效果。
    """
    if start_step < 0 or start_step >= len(trajectory.records):
        raise IndexError(f"start_step={start_step} 超出轨迹范围 [0, {len(trajectory.records) - 1}]")
    snap = trajectory.records[start_step].snapshot
    if snap is None:
        raise ValueError(f"第 {start_step} 步未录制物理快照，无法断点回放。")

    obs = backend.restore_snapshot(snap)
    if override_policy is not None:
        override_policy.reset(trajectory.scenario.instruction)

    policy_name = override_policy.name if override_policy else f"{trajectory.policy_name}_replay"
    replayed = EpisodeTrajectory(
        scenario=trajectory.scenario,
        backend_name=backend.name,
        policy_name=policy_name,
    )
    stable_counter = 0

    for idx in range(start_step, trajectory.scenario.max_episode_steps):
        if override_policy is not None:
            action = override_policy.act(obs)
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

    if not replayed.task_success:
        replayed.terminated_reason = "max_steps"

    return replayed
