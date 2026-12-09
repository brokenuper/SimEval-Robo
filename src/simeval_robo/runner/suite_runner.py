"""Batch test suite orchestrator and Markdown/JSON report generator."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import List, Optional

from simeval_robo.backends import create_backend
from simeval_robo.bridge.base import AgentPolicy, AlgorithmBridge
from simeval_robo.bridge.local_bridge import LocalNonInvasiveBridge
from simeval_robo.bridge.socket_bridge import SocketNonInvasiveBridge
from simeval_robo.core.config import load_scenario_suite
from simeval_robo.core.types import EpisodeEvaluationReport, EpisodeTrajectory
from simeval_robo.metrics import (
    AIEvaluator,
    compute_composite_score,
    compute_physics_metrics,
)
from simeval_robo.recorder import save_trajectory


def create_bridge(bridge_name: str = "local") -> AlgorithmBridge:
    key = bridge_name.strip().lower()
    if key == "local":
        return LocalNonInvasiveBridge()
    if key in ("socket", "tcp"):
        return SocketNonInvasiveBridge()
    raise ValueError(f"Unsupported runner bridge: {bridge_name!r} (choose 'local' or 'socket')")


def run_evaluation_suite(
    suite_path: str | Path,
    policy: AgentPolicy,
    backend_name: Optional[str] = None,
    bridge_name: str = "local",
    ai_mode: str = "auto",
    output_dir: Optional[str | Path] = None,
    save_all_trajectories: bool = False,
) -> List[EpisodeEvaluationReport]:
    """Execute every scenario/seed in a YAML suite and produce structured evaluation reports."""
    suite_name, default_backend, scenarios = load_scenario_suite(suite_path)
    chosen_backend = backend_name or default_backend

    backend = create_backend(chosen_backend)
    bridge = create_bridge(bridge_name)
    evaluator = AIEvaluator(mode=ai_mode)

    reports: List[EpisodeEvaluationReport] = []
    trajectories: List[EpisodeTrajectory] = []

    try:
        for sc in scenarios:
            traj = bridge.run_episode(backend, sc, policy, record_snapshots=True)
            physics = compute_physics_metrics(traj)
            ai_eval = evaluator.evaluate(traj, physics)
            composite = compute_composite_score(physics, ai_eval)

            reports.append(
                EpisodeEvaluationReport(
                    scenario_name=sc.name,
                    seed=sc.seed,
                    policy_name=policy.name,
                    backend_name=backend.name,
                    physics=physics,
                    ai_eval=ai_eval,
                    composite_score=composite,
                )
            )
            trajectories.append(traj)
    finally:
        backend.close()

    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        for idx, (rep, traj) in enumerate(zip(reports, trajectories)):
            if save_all_trajectories or not rep.physics.task_success:
                save_trajectory(
                    traj,
                    out_root / "recordings" / f"{idx:02d}_{rep.scenario_name}_seed{rep.seed}.json",
                )
        write_report_files(suite_name, reports, out_root)

    return reports


def write_report_files(
    suite_name: str,
    reports: List[EpisodeEvaluationReport],
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Write machine-readable JSON and human-readable Markdown summary reports."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    json_file = out_path / "evaluation_report.json"
    serializable = [
        {
            "scenario_name": r.scenario_name,
            "seed": r.seed,
            "policy_name": r.policy_name,
            "backend_name": r.backend_name,
            "composite_score": r.composite_score,
            "physics": asdict(r.physics),
            "ai_eval": {
                **asdict(r.ai_eval),
                "failure_category": r.ai_eval.failure_category.value,
            },
        }
        for r in reports
    ]
    json_file.write_text(json.dumps({"suite": suite_name, "episodes": serializable}, indent=2, ensure_ascii=False), encoding="utf-8")

    md_file = out_path / "evaluation_report.md"
    total = len(reports)
    successes = sum(1 for r in reports if r.physics.task_success)
    avg_comp = sum(r.composite_score for r in reports) / max(1, total)

    lines = [
        f"# SimEval-Robo 仿真评测报告 — `{suite_name}`",
        "",
        f"- **测试集用例总数**: {total}",
        f"- **任务成功率**: {successes}/{total} ({(successes / max(1, total)) * 100:.1f}%)",
        f"- **平均综合评分 (Composite Score)**: {avg_comp:.2f} / 100.0",
        "",
        "## 分用例明细",
        "",
        "| 用例名称 | Seed | 策略 | 成功 | 目标误差 (mm) | 路径效率 | 碰撞 | AI 评分 | 归因分类 | 综合分 |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |",
    ]
    for r in reports:
        p = r.physics
        a = r.ai_eval
        ok_str = "PASS" if p.task_success else "FAIL"
        lines.append(
            f"| {r.scenario_name} | {r.seed} | {r.policy_name} | {ok_str} | "
            f"{p.goal_position_error_m * 1000:.1f} | {p.path_efficiency:.2f} | "
            f"{p.collision_count} | {a.overall_score:.1f} | `{a.failure_category.value}` | **{r.composite_score:.1f}** |"
        )

    lines.extend(["", "## AI 行为诊断与改进建议", ""])
    for r in reports:
        a = r.ai_eval
        lines.append(f"### `{r.scenario_name}` (seed={r.seed}, mode={a.evaluator_mode})")
        lines.append(f"- **诊断摘要**: {a.diagnosis_summary}")
        lines.append(
            f"- **分项得分**: 指令对齐 `{a.instruction_alignment:.1f}` | "
            f"接近策略 `{a.approach_strategy:.1f}` | "
            f"动作自然度 `{a.motion_naturalness:.1f}` | "
            f"安全意识 `{a.safety_awareness:.1f}`"
        )
        if a.improvement_suggestions:
            lines.append("- **改进建议**:")
            for sug in a.improvement_suggestions:
                lines.append(f"  - {sug}")
        lines.append("")

    md_file.write_text("\n".join(lines), encoding="utf-8")
    return json_file, md_file
