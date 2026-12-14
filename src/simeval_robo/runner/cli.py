"""SimEval-Robo 命令行评测入口（对应 simeval-run 命令）。"""

import argparse
import os

from simeval_robo.policies import BaselineIKPickPlacePolicy, FlawedPrematureGraspPolicy
from simeval_robo.runner.suite_runner import run_evaluation_suite


def main():
    parser = argparse.ArgumentParser(description="运行 SimEval-Robo 闭环仿真与 AI 混合评测。")
    parser.add_argument(
        "--suite",
        default="configs/scenarios/pick_place_standard.yaml",
        help="YAML 场景测试集文件路径。",
    )
    parser.add_argument(
        "--policy",
        default="baseline",
        choices=["baseline", "flawed"],
        help="选择内置解耦策略（ROS2 模式下策略由外部算法容器提供）。",
    )
    parser.add_argument(
        "--backend",
        default=None,
        choices=["kinematic_local", "isaac_sim"],
        help="覆盖 YAML 中的默认仿真后端。",
    )
    parser.add_argument(
        "--bridge",
        default="local",
        choices=["local", "socket", "ros2"],
        help="非侵入式算法通信桥类型。",
    )
    parser.add_argument(
        "--ai-mode",
        default="auto",
        choices=["auto", "llm_judge", "heuristic_offline"],
        help="AI 语义评测器模式。",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/latest",
        help="评测报告与失败录像的输出目录。",
    )
    parser.add_argument(
        "--save-all",
        action="store_true",
        help="保存所有回合的轨迹快照（默认仅保存失败回合）。",
    )
    args = parser.parse_args()

    policy = BaselineIKPickPlacePolicy() if args.policy == "baseline" else FlawedPrematureGraspPolicy()

    reports = run_evaluation_suite(
        suite_path=args.suite,
        policy=policy,
        backend_name=args.backend,
        bridge_name=args.bridge,
        ai_mode=args.ai_mode,
        output_dir=args.output_dir,
        save_all_trajectories=args.save_all,
    )

    print(f"已完成 {len(reports)} 个评测回合，报告输出目录: {os.path.abspath(args.output_dir)}")
    for r in reports:
        status = "PASS" if r.physics.task_success else "FAIL"
        print(
            f"  [{status}] {r.scenario_name} (seed={r.seed}) | "
            f"score={r.composite_score:.1f} | category={r.ai_eval.failure_category.value}"
        )


if __name__ == "__main__":
    main()
