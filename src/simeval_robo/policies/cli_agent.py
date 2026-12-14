"""独立进程策略客户端入口：支持通过 ROS2 话题或 TCP JSON-Lines 连接仿真服务端。"""

import argparse

from simeval_robo.bridge.ros2_bridge import run_ros2_policy_agent
from simeval_robo.bridge.socket_bridge import SocketPolicyClient
from simeval_robo.policies.baseline_ik_policy import BaselineIKPickPlacePolicy
from simeval_robo.policies.flawed_policies import FlawedPrematureGraspPolicy


def main():
    parser = argparse.ArgumentParser(description="启动独立的 SimEval-Robo 策略客户端进程。")
    parser.add_argument(
        "--bridge",
        default="ros2",
        choices=["ros2", "socket"],
        help="与仿真端通信的桥接协议（默认 ros2）。",
    )
    parser.add_argument(
        "--policy",
        default="baseline",
        choices=["baseline", "flawed"],
        help="选择内置解耦策略。",
    )
    parser.add_argument("--host", default="127.0.0.1", help="TCP 模式下的服务端地址。")
    parser.add_argument("--port", type=int, default=9000, help="TCP 模式下的服务端端口。")
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=0,
        help="ROS2 模式下完成指定回合数后自动退出（0 表示不限制）。",
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=0.0,
        help="ROS2 模式下至少完成 1 回合后，空闲超过该秒数自动退出（0 表示常驻）。",
    )
    args = parser.parse_args()

    policy = BaselineIKPickPlacePolicy() if args.policy == "baseline" else FlawedPrematureGraspPolicy()

    if args.bridge == "ros2":
        run_ros2_policy_agent(
            policy=policy,
            max_episodes=args.max_episodes,
            idle_timeout_s=args.idle_timeout,
        )
    else:
        client = SocketPolicyClient(args.host, args.port, policy)
        client.serve_once()


if __name__ == "__main__":
    main()
