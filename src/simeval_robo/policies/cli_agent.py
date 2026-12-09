"""Standalone decoupled policy process communicating over TCP JSON-RPC."""

from __future__ import annotations

import argparse

from simeval_robo.bridge.socket_bridge import SocketPolicyClient
from simeval_robo.policies.baseline_ik_policy import BaselineIKPickPlacePolicy
from simeval_robo.policies.flawed_policies import FlawedPrematureGraspPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a decoupled SimEval-Robo policy client.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--policy", default="baseline", choices=["baseline", "flawed"])
    args = parser.parse_args()

    policy = BaselineIKPickPlacePolicy() if args.policy == "baseline" else FlawedPrematureGraspPolicy()
    client = SocketPolicyClient(args.host, args.port, policy)
    client.serve_once()


if __name__ == "__main__":
    main()
