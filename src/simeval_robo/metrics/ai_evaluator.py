"""Layer 2: AI-based semantic behavior evaluator & failure-taxonomy attribution engine.

Supports:
  1. `llm_judge`: Calls an OpenAI-compatible / Gemini LLM API using extracted trajectory
     keyframes and physics telemetry.
  2. `heuristic_offline`: Deterministic, reproducible offline rubric & root-cause classifier
     for CI pipelines and air-gapped environments without external API keys.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional
import numpy as np

from simeval_robo.core.types import (
    AIEvaluationResult,
    EpisodeTrajectory,
    FailureCategory,
    PhysicsMetrics,
)


def extract_keyframe_summary(trajectory: EpisodeTrajectory) -> List[Dict[str, Any]]:
    """Select semantic keyframes (Start, Pre-Grasp, Grasp/Mid, Peak-Lift, Place/End) for AI review."""
    records = trajectory.records
    if not records:
        return []

    n = len(records)
    candidate_indices = sorted(
        {
            0,
            max(0, n // 5),
            max(0, (2 * n) // 5),
            max(0, (3 * n) // 5),
            max(0, (4 * n) // 5),
            n - 1,
        }
    )

    # Also include first grasp frame and first collision frame if present
    for r in records:
        if r.ground_truth.is_grasped:
            candidate_indices.append(r.step_idx)
            break
    for r in records:
        if r.ground_truth.collision_events:
            candidate_indices.append(r.step_idx)
            break

    keyframes: List[Dict[str, Any]] = []
    for idx in sorted(set(candidate_indices)):
        if idx >= n:
            continue
        rec = records[idx]
        gt = rec.ground_truth
        keyframes.append(
            {
                "step": rec.step_idx,
                "t_s": round(gt.sim_time_s, 3),
                "eef_pos": [round(x, 3) for x in gt.eef_pos],
                "obj_pos": [round(x, 3) for x in gt.object_pos],
                "detected_obj_pos": [round(x, 3) for x in rec.observation.detected_object_pos],
                "gripper": round(gt.gripper_opening, 2),
                "is_grasped": gt.is_grasped,
                "collisions": gt.collision_events,
            }
        )
    return keyframes


class AIEvaluator:
    """Hybrid AI semantic evaluator with LLM-as-a-Judge + deterministic offline mode."""

    def __init__(
        self,
        mode: str = "auto",
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        self.requested_mode = mode
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL") or None

    def evaluate(self, trajectory: EpisodeTrajectory, physics: PhysicsMetrics) -> AIEvaluationResult:
        use_llm = (
            self.requested_mode == "llm_judge"
            or (self.requested_mode == "auto" and bool(self.api_key))
        )
        if use_llm and self.api_key:
            try:
                return self._evaluate_via_llm(trajectory, physics)
            except Exception:
                # Safe fallback to offline evaluator if API call fails
                pass
        return self._evaluate_offline(trajectory, physics)

    def _evaluate_via_llm(self, trajectory: EpisodeTrajectory, physics: PhysicsMetrics) -> AIEvaluationResult:
        from openai import OpenAI  # type: ignore

        keyframes = extract_keyframe_summary(trajectory)
        prompt_payload = {
            "instruction": trajectory.scenario.instruction,
            "scenario_name": trajectory.scenario.name,
            "policy_name": trajectory.policy_name,
            "physics_metrics": {
                "task_success": physics.task_success,
                "goal_position_error_m": physics.goal_position_error_m,
                "grasp_achieved": physics.grasp_achieved,
                "grasp_drop_count": physics.grasp_drop_count,
                "path_efficiency": physics.path_efficiency,
                "trajectory_jerk_rms": physics.trajectory_jerk_rms,
                "collision_count": physics.collision_count,
                "joint_limit_violations": physics.joint_limit_violations,
                "steps_taken": physics.steps_taken,
            },
            "keyframes": keyframes,
            "allowed_failure_categories": [c.value for c in FailureCategory],
        }

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        resp = client.chat.completions.create(
            model=self.model,
            temperature=0.1,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert Robotics Simulation & Embodied AI Evaluator. "
                        "Analyze the pick-and-place trajectory keyframes and physics metrics. "
                        "Return strict JSON with keys: overall_score (0-100), instruction_alignment (0-100), "
                        "approach_strategy (0-100), motion_naturalness (0-100), safety_awareness (0-100), "
                        "failure_category (one of allowed_failure_categories), diagnosis_summary (string), "
                        "improvement_suggestions (list of strings), keyframe_notes (list of strings)."
                    ),
                },
                {"role": "user", "content": json.dumps(prompt_payload, ensure_ascii=False)},
            ],
        )
        content = resp.choices[0].message.content or "{}"
        data = json.loads(content)
        return AIEvaluationResult(
            evaluator_mode="llm_judge",
            overall_score=float(data.get("overall_score", 50.0)),
            instruction_alignment=float(data.get("instruction_alignment", 50.0)),
            approach_strategy=float(data.get("approach_strategy", 50.0)),
            motion_naturalness=float(data.get("motion_naturalness", 50.0)),
            safety_awareness=float(data.get("safety_awareness", 50.0)),
            failure_category=FailureCategory(data.get("failure_category", FailureCategory.SUCCESS.value)),
            diagnosis_summary=str(data.get("diagnosis_summary", "")),
            improvement_suggestions=[str(x) for x in data.get("improvement_suggestions", [])],
            keyframe_notes=[str(x) for x in data.get("keyframe_notes", [])],
        )

    def _evaluate_offline(self, trajectory: EpisodeTrajectory, physics: PhysicsMetrics) -> AIEvaluationResult:
        records = trajectory.records
        keyframes = extract_keyframe_summary(trajectory)

        # Inspect semantic indicators across records
        premature_closes = 0
        max_ik_res = 0.0
        max_perception_err = 0.0
        min_obj_dist = float("inf")
        max_lift_z = 0.0
        oscillation_steps = 0

        for idx, rec in enumerate(records):
            gt = rec.ground_truth
            eef = np.asarray(gt.eef_pos)
            obj = np.asarray(gt.object_pos)
            det = np.asarray(rec.observation.detected_object_pos)

            dist = float(np.linalg.norm(eef - obj))
            min_obj_dist = min(min_obj_dist, dist)
            max_lift_z = max(max_lift_z, float(obj[2]))
            max_ik_res = max(max_ik_res, gt.ik_residual_m)
            max_perception_err = max(max_perception_err, float(np.linalg.norm(det - obj)))

            if (not gt.is_grasped) and rec.action.gripper_target < 0.35 and dist > 0.07:
                premature_closes += 1

            if idx >= 2:
                v1 = eef - np.asarray(records[idx - 1].ground_truth.eef_pos)
                v0 = np.asarray(records[idx - 1].ground_truth.eef_pos) - np.asarray(
                    records[idx - 2].ground_truth.eef_pos
                )
                if np.linalg.norm(v1) > 0.004 and np.linalg.norm(v0) > 0.004:
                    cos_sim = float(np.dot(v1, v0) / (np.linalg.norm(v1) * np.linalg.norm(v0)))
                    if cos_sim < -0.5:
                        oscillation_steps += 1

        # Sub-scores (0-100)
        instruction_alignment = 100.0 if physics.task_success else (
            58.0 if physics.grasp_achieved else 22.0
        )
        if not physics.task_success and physics.goal_position_error_m < 0.15:
            instruction_alignment += 15.0

        approach_strategy = 95.0
        if not physics.grasp_achieved:
            approach_strategy -= min(45.0, min_obj_dist * 220.0)
        if premature_closes > 3:
            approach_strategy -= min(35.0, premature_closes * 2.5)
        if physics.path_efficiency < 0.55:
            approach_strategy -= (0.55 - physics.path_efficiency) * 40.0
        approach_strategy = float(np.clip(approach_strategy, 0.0, 100.0))

        # Motion naturalness penalized by excessive jerk (20Hz discrete transitions) and direction reversals
        jerk_penalty = max(0.0, (physics.trajectory_jerk_rms - 120.0) * 0.12)
        osc_penalty = oscillation_steps * 2.5
        motion_naturalness = float(np.clip(95.0 - jerk_penalty - osc_penalty, 0.0, 100.0))

        safety_awareness = float(
            np.clip(
                100.0 - physics.collision_count * 12.0 - physics.joint_limit_violations * 8.0,
                0.0,
                100.0,
            )
        )

        # Failure taxonomy attribution
        suggestions: List[str] = []
        if physics.task_success and physics.collision_count == 0:
            category = FailureCategory.SUCCESS
            diagnosis = (
                f"任务成功完成（目标误差 {physics.goal_position_error_m * 1000:.1f} mm，"
                f"路径效率 {physics.path_efficiency:.2f}，零碰撞）。"
            )
        elif physics.collision_count > 0 and (not physics.task_success or physics.collision_count >= 3):
            category = FailureCategory.COLLISION_APPROACH
            diagnosis = (
                f"发生 {physics.collision_count} 次环境/障碍物碰撞，说明接近或搬运阶段高度规划余量不足。"
            )
            suggestions.append("在 Pre-Grasp 与 Transfer 阶段提高安全抬升高度（clearance >= obstacle_top + 0.08 m）。")
        elif max_ik_res > 0.025:
            category = FailureCategory.KINEMATIC_UNREACHABLE
            diagnosis = f"逆运动学求解出现显著残差（{max_ik_res:.3f} m），目标位姿可能接近奇异点或工作空间边界。"
            suggestions.append("检查目标位姿姿态约束，引入多初始种子 IK 或关节空间路径规划。")
        elif physics.joint_limit_violations > 2:
            category = FailureCategory.JOINT_LIMIT_FAULT
            diagnosis = f"连续触发 {physics.joint_limit_violations} 次关节物理限位。"
            suggestions.append("在端侧控制器中加入关节软限位约束与零空间避限位项。")
        elif (not physics.grasp_achieved) and premature_closes > 3:
            category = FailureCategory.PREMATURE_GRASP
            diagnosis = f"夹爪在距离物体较远时提前闭合（{premature_closes} 步），导致空抓失败。"
            suggestions.append("增加末端位置收敛判据（dist < 0.025 m 且速度收敛）后再触发夹爪闭合。")
        elif physics.grasp_drop_count > 0:
            category = FailureCategory.SLIP_DROP
            diagnosis = f"抓取后发生 {physics.grasp_drop_count} 次滑落/中途掉落。"
            suggestions.append("降低搬运阶段末端加速度峰值并增加夹爪闭合保持时间。")
        elif (not physics.task_success) and max_perception_err > 0.025:
            category = FailureCategory.PERCEPTION_OFFSET
            diagnosis = f"观测噪声峰值达 {max_perception_err * 1000:.1f} mm，导致定位偏移抓偏。"
            suggestions.append("在算法端引入多帧滑动平均 / 卡尔曼滤波以抑制 RGB-D 观测抖动。")
        elif not physics.task_success:
            category = FailureCategory.TIMEOUT_OSCILLATION
            diagnosis = f"未能在最大步数（{trajectory.scenario.max_episode_steps} 步）内稳定完成放置，方向反转 {oscillation_steps} 次。"
            suggestions.append("调优状态机切换阈值并增加到位滞回控制（hysteresis）避免震荡。")
        else:
            category = FailureCategory.SUCCESS
            diagnosis = (
                f"任务基本完成，但过程中存在 {physics.collision_count} 次轻微接触，建议优化避障轨迹。"
            )
            suggestions.append("优化路径曲率与障碍物周围安全包络。")

        if physics.trajectory_jerk_rms > 250.0:
            suggestions.append(f"轨迹 Jerk RMS 偏高（{physics.trajectory_jerk_rms:.1f} m/s^3），建议加入梯形/S 曲线速度规划。")

        overall = float(
            np.clip(
                0.35 * instruction_alignment
                + 0.25 * approach_strategy
                + 0.20 * motion_naturalness
                + 0.20 * safety_awareness,
                0.0,
                100.0,
            )
        )

        notes = [
            f"step={kf['step']} t={kf['t_s']}s eef={kf['eef_pos']} grasped={kf['is_grasped']}"
            for kf in keyframes[:4]
        ]

        return AIEvaluationResult(
            evaluator_mode="heuristic_offline",
            overall_score=round(overall, 2),
            instruction_alignment=round(instruction_alignment, 2),
            approach_strategy=round(approach_strategy, 2),
            motion_naturalness=round(motion_naturalness, 2),
            safety_awareness=round(safety_awareness, 2),
            failure_category=category,
            diagnosis_summary=diagnosis,
            improvement_suggestions=suggestions,
            keyframe_notes=notes,
        )


def compute_composite_score(physics: PhysicsMetrics, ai_eval: AIEvaluationResult) -> float:
    """Fuse deterministic Layer-1 physics metrics and Layer-2 AI semantic rubric into [0, 100]."""
    success_term = 40.0 if physics.task_success else max(0.0, 15.0 - physics.goal_position_error_m * 40.0)
    efficiency_term = 12.0 * physics.path_efficiency
    smoothness_term = 8.0 * float(np.exp(-max(0.0, physics.trajectory_jerk_rms - 100.0) / 300.0))
    safety_term = max(0.0, 10.0 - physics.collision_count * 3.5 - physics.joint_limit_violations * 2.0)
    ai_term = 0.30 * ai_eval.overall_score
    return round(float(np.clip(success_term + efficiency_term + smoothness_term + safety_term + ai_term, 0.0, 100.0)), 2)
