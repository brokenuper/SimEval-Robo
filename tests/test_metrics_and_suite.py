from pathlib import Path

from simeval_robo.core.types import FailureCategory
from simeval_robo.policies import BaselineIKPickPlacePolicy, FlawedPrematureGraspPolicy
from simeval_robo.runner import run_evaluation_suite


def test_baseline_vs_flawed_policy_evaluation(tmp_path):
    suite_path = Path("configs/scenarios/pick_place_standard.yaml")

    baseline_reports = run_evaluation_suite(
        suite_path=suite_path,
        policy=BaselineIKPickPlacePolicy(),
        backend_name="kinematic_local",
        bridge_name="local",
        ai_mode="heuristic_offline",
        output_dir=tmp_path / "baseline_out",
    )
    assert len(baseline_reports) == 3
    assert all(r.physics.task_success for r in baseline_reports)
    assert all(r.ai_eval.failure_category == FailureCategory.SUCCESS for r in baseline_reports)
    assert all(r.composite_score >= 80.0 for r in baseline_reports)
    assert (tmp_path / "baseline_out" / "evaluation_report.md").exists()
    assert (tmp_path / "baseline_out" / "evaluation_report.json").exists()

    flawed_reports = run_evaluation_suite(
        suite_path=suite_path,
        policy=FlawedPrematureGraspPolicy(),
        backend_name="kinematic_local",
        bridge_name="local",
        ai_mode="heuristic_offline",
        output_dir=tmp_path / "flawed_out",
    )
    assert len(flawed_reports) == 3
    assert not any(r.physics.task_success for r in flawed_reports)
    assert all(r.ai_eval.failure_category == FailureCategory.PREMATURE_GRASP for r in flawed_reports)
    assert all(r.composite_score < 55.0 for r in flawed_reports)
    # Failed episodes should automatically persist flight-recorder snapshots
    recordings = list((tmp_path / "flawed_out" / "recordings").glob("*.json"))
    assert len(recordings) == 3


def test_obstacle_stress_suite_with_baseline(tmp_path):
    suite_path = Path("configs/scenarios/pick_place_obstacle_stress.yaml")
    reports = run_evaluation_suite(
        suite_path=suite_path,
        policy=BaselineIKPickPlacePolicy(),
        backend_name="kinematic_local",
        bridge_name="local",
        ai_mode="heuristic_offline",
        output_dir=tmp_path / "stress_out",
    )
    assert len(reports) == 3
    assert all(r.physics.task_success for r in reports)
    assert all(r.physics.collision_count == 0 for r in reports)
