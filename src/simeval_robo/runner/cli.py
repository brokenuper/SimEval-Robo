"""CLI entry point for SimEval-Robo evaluation runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from simeval_robo.policies import BaselineIKPickPlacePolicy, FlawedPrematureGraspPolicy
from simeval_robo.runner.suite_runner import run_evaluation_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SimEval-Robo closed-loop simulation & AI evaluation.")
    parser.add_argument(
        "--suite",
        default="configs/scenarios/pick_place_standard.yaml",
        help="Path to YAML scenario suite.",
    )
    parser.add_argument(
        "--policy",
        default="baseline",
        choices=["baseline", "flawed"],
        help="Built-in decoupled policy to evaluate.",
    )
    parser.add_argument(
        "--backend",
        default=None,
        choices=["kinematic_local", "isaac_sim"],
        help="Override simulation backend.",
    )
    parser.add_argument(
        "--bridge",
        default="local",
        choices=["local", "socket"],
        help="Non-invasive algorithm communication bridge.",
    )
    parser.add_argument(
        "--ai-mode",
        default="auto",
        choices=["auto", "llm_judge", "heuristic_offline"],
        help="AI semantic evaluator mode.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/latest",
        help="Directory for evaluation_report.json, evaluation_report.md, and recordings.",
    )
    parser.add_argument(
        "--save-all",
        action="store_true",
        help="Save flight-recorder snapshots for all episodes (not only failures).",
    )
    args = parser.parse_args()

    policy = (
        BaselineIKPickPlacePolicy()
        if args.policy == "baseline"
        else FlawedPrematureGraspPolicy()
    )

    reports = run_evaluation_suite(
        suite_path=args.suite,
        policy=policy,
        backend_name=args.backend,
        bridge_name=args.bridge,
        ai_mode=args.ai_mode,
        output_dir=args.output_dir,
        save_all_trajectories=args.save_all,
    )

    print(f"Completed {len(reports)} episodes. Reports written to {Path(args.output_dir).resolve()}")
    for r in reports:
        status = "PASS" if r.physics.task_success else "FAIL"
        print(
            f"  [{status}] {r.scenario_name} (seed={r.seed}) | "
            f"score={r.composite_score:.1f} | category={r.ai_eval.failure_category.value}"
        )


if __name__ == "__main__":
    main()
