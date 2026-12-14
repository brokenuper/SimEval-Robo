"""批量评测调度、物理+AI 混合打分与障碍物压力集回归测试。"""

import os

from simeval_robo.core.types import FailureCategory
from simeval_robo.policies import BaselineIKPickPlacePolicy, FlawedPrematureGraspPolicy
from simeval_robo.runner import run_evaluation_suite


def test_baseline_vs_flawed_policy_evaluation(tmp_path):
    """对比基线策略与提前闭爪缺陷策略的评测得分、失败归因与自动录像行为。"""
    suite_path = "configs/scenarios/pick_place_standard.yaml"
    baseline_dir = os.path.join(str(tmp_path), "baseline_out")
    flawed_dir = os.path.join(str(tmp_path), "flawed_out")

    baseline_reports = run_evaluation_suite(
        suite_path=suite_path,
        policy=BaselineIKPickPlacePolicy(),
        backend_name="kinematic_local",
        bridge_name="local",
        ai_mode="heuristic_offline",
        output_dir=baseline_dir,
    )
    assert len(baseline_reports) == 3
    assert all(r.physics.task_success for r in baseline_reports)
    assert all(r.ai_eval.failure_category == FailureCategory.SUCCESS for r in baseline_reports)
    assert all(r.composite_score >= 80.0 for r in baseline_reports)
    assert os.path.exists(os.path.join(baseline_dir, "evaluation_report.md"))
    assert os.path.exists(os.path.join(baseline_dir, "evaluation_report.json"))

    flawed_reports = run_evaluation_suite(
        suite_path=suite_path,
        policy=FlawedPrematureGraspPolicy(),
        backend_name="kinematic_local",
        bridge_name="local",
        ai_mode="heuristic_offline",
        output_dir=flawed_dir,
    )
    assert len(flawed_reports) == 3
    assert not any(r.physics.task_success for r in flawed_reports)
    assert all(r.ai_eval.failure_category == FailureCategory.PREMATURE_GRASP for r in flawed_reports)
    assert all(r.composite_score < 55.0 for r in flawed_reports)

    # 失败用例应自动保存飞行记录仪轨迹快照
    rec_dir = os.path.join(flawed_dir, "recordings")
    recordings = [f for f in os.listdir(rec_dir) if f.endswith(".json")]
    assert len(recordings) == 3


def test_obstacle_stress_suite_with_baseline(tmp_path):
    """验证基线策略在桌面障碍物与高感知噪声压力测试集上零碰撞通过。"""
    suite_path = "configs/scenarios/pick_place_obstacle_stress.yaml"
    stress_dir = os.path.join(str(tmp_path), "stress_out")
    reports = run_evaluation_suite(
        suite_path=suite_path,
        policy=BaselineIKPickPlacePolicy(),
        backend_name="kinematic_local",
        bridge_name="local",
        ai_mode="heuristic_offline",
        output_dir=stress_dir,
    )
    assert len(reports) == 3
    assert all(r.physics.task_success for r in reports)
    assert all(r.physics.collision_count == 0 for r in reports)
