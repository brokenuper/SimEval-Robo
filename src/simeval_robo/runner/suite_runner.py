"""批量场景测试集调度与 JSON / Markdown 评测报告生成模块。"""

from dataclasses import asdict
import json
import os

from simeval_robo.backends import create_backend
from simeval_robo.bridge.local_bridge import LocalNonInvasiveBridge
from simeval_robo.bridge.ros2_bridge import ROS2NonInvasiveBridge
from simeval_robo.bridge.socket_bridge import SocketNonInvasiveBridge
from simeval_robo.core.config import load_scenario_suite
from simeval_robo.core.types import EpisodeEvaluationReport
from simeval_robo.metrics import (
    AIEvaluator,
    compute_composite_score,
    compute_physics_metrics,
)
from simeval_robo.recorder import save_trajectory


def create_bridge(bridge_name="local"):
    """按名称创建通信桥实例（支持进程内 local、TCP socket 与 ROS2 ros2）。"""
    key = bridge_name.strip().lower()
    if key == "local":
        return LocalNonInvasiveBridge()
    if key in ("socket", "tcp"):
        return SocketNonInvasiveBridge()
    if key == "ros2":
        return ROS2NonInvasiveBridge()
    raise ValueError(f"不支持的通信桥类型: {bridge_name}（可选 'local'、'socket' 或 'ros2'）")


def run_evaluation_suite(
    suite_path,
    policy,
    backend_name=None,
    bridge_name="local",
    ai_mode="auto",
    output_dir=None,
    save_all_trajectories=False,
):
    """批量运行 YAML 测试集中的所有场景与随机种子，输出物理+AI 评测报告。"""
    suite_name, default_backend, scenarios = load_scenario_suite(suite_path)
    chosen_backend = backend_name or default_backend

    backend = create_backend(chosen_backend)
    bridge = create_bridge(bridge_name)
    evaluator = AIEvaluator(mode=ai_mode)

    reports = []
    trajectories = []

    try:
        for idx, sc in enumerate(scenarios):
            traj = bridge.run_episode(backend, sc, policy, record_snapshots=True)
            physics = compute_physics_metrics(traj)
            ai_eval = evaluator.evaluate(traj, physics)
            composite = compute_composite_score(physics, ai_eval)

            # 若后端支持真相机渲染且指定了输出目录，保存回合结束关键帧供视觉检查与 VLM 评审
            if output_dir is not None and hasattr(backend, "save_rgb_frame"):
                kf_path = os.path.join(output_dir, "keyframes", f"{idx:02d}_{sc.name}_seed{sc.seed}.png")
                backend.save_rgb_frame(kf_path)

            reports.append(
                EpisodeEvaluationReport(
                    scenario_name=sc.name,
                    seed=sc.seed,
                    policy_name=traj.policy_name,
                    backend_name=backend.name,
                    physics=physics,
                    ai_eval=ai_eval,
                    composite_score=composite,
                )
            )
            trajectories.append(traj)

        # 在关闭仿真后端前写出报告与失败录像（Isaac Sim 关闭时可能直接退出进程）
        if output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)
            for idx, (rep, traj) in enumerate(zip(reports, trajectories)):
                if save_all_trajectories or not rep.physics.task_success:
                    rec_name = f"{idx:02d}_{rep.scenario_name}_seed{rep.seed}.json"
                    rec_path = os.path.join(output_dir, "recordings", rec_name)
                    save_trajectory(traj, rec_path)
            write_report_files(suite_name, reports, output_dir)
    finally:
        # 先关闭通信桥（释放 ROS2 节点）再关闭仿真后端（关闭 Isaac Sim），避免析构顺序冲突
        bridge.close()
        backend.close()

    return reports


def write_report_files(suite_name, reports, out_dir):
    """写出机器可读的 evaluation_report.json 与人工可读的 evaluation_report.md。"""
    os.makedirs(out_dir, exist_ok=True)

    json_file = os.path.join(out_dir, "evaluation_report.json")
    serializable = []
    for r in reports:
        ai_dict = asdict(r.ai_eval)
        ai_dict["failure_category"] = r.ai_eval.failure_category.value
        serializable.append(
            {
                "scenario_name": r.scenario_name,
                "seed": r.seed,
                "policy_name": r.policy_name,
                "backend_name": r.backend_name,
                "composite_score": r.composite_score,
                "physics": asdict(r.physics),
                "ai_eval": ai_dict,
            }
        )

    with open(json_file, "w", encoding="utf-8") as f:
        json.dump({"suite": suite_name, "episodes": serializable}, f, indent=2, ensure_ascii=False)

    md_file = os.path.join(out_dir, "evaluation_report.md")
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

    with open(md_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return json_file, md_file
