"""Cross-process TCP JSON-Lines RPC bridge for truly decoupled external algorithm processes."""

from __future__ import annotations

import json
import socket
import threading
import time
from typing import Optional, Tuple

from simeval_robo.backends.base import SimBackend
from simeval_robo.bridge.base import (
    AgentPolicy,
    AlgorithmBridge,
    check_episode_completion,
)
from simeval_robo.core.types import (
    AgentObservation,
    ControlAction,
    EpisodeTrajectory,
    ScenarioConfig,
    StepRecord,
)


def _send_json_line(conn: socket.socket, payload: dict) -> None:
    data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    conn.sendall(data)


def _recv_json_line(file_obj) -> Optional[dict]:
    line = file_obj.readline()
    if not line:
        return None
    return json.loads(line.decode("utf-8"))


class SocketBridgeServer:
    """TCP JSON-Lines server driving a SimBackend episode with a remote client process."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(1)
        self.address: Tuple[str, int] = self._sock.getsockname()

    def run_episode_with_remote(
        self,
        backend: SimBackend,
        scenario: ScenarioConfig,
        policy_name: str = "remote_tcp_policy",
        record_snapshots: bool = True,
        accept_timeout_s: float = 10.0,
    ) -> EpisodeTrajectory:
        self._sock.settimeout(accept_timeout_s)
        conn, _ = self._sock.accept()
        conn.settimeout(accept_timeout_s)
        rfile = conn.makefile("rb")
        try:
            obs = backend.reset(scenario)
            _send_json_line(conn, {"type": "reset", "instruction": scenario.instruction})

            trajectory = EpisodeTrajectory(
                scenario=scenario,
                backend_name=backend.name,
                policy_name=policy_name,
            )
            stable_counter = 0

            for step_idx in range(scenario.max_episode_steps):
                t0 = time.perf_counter_ns()
                _send_json_line(conn, {"type": "obs", "payload": obs.to_dict()})
                reply = _recv_json_line(rfile)
                t1 = time.perf_counter_ns()
                if reply is None or reply.get("type") != "action":
                    trajectory.terminated_reason = "remote_disconnected"
                    break

                action = ControlAction.from_dict(reply["payload"])
                snapshot = backend.export_snapshot() if record_snapshots else None
                next_obs = backend.step(action)
                gt = backend.get_ground_truth()

                trajectory.records.append(
                    StepRecord(
                        step_idx=step_idx,
                        observation=obs,
                        action=action,
                        ground_truth=gt,
                        control_latency_ms=round((t1 - t0) / 1e6, 4),
                        snapshot=snapshot,
                    )
                )

                done, stable_counter, reason = check_episode_completion(gt, scenario, stable_counter)
                if done:
                    trajectory.terminated_reason = reason
                    trajectory.task_success = True
                    break
                obs = next_obs
            else:
                trajectory.terminated_reason = "max_steps"
                trajectory.task_success = False

            _send_json_line(conn, {"type": "done", "task_success": trajectory.task_success})
            return trajectory
        finally:
            rfile.close()
            conn.close()

    def close(self) -> None:
        self._sock.close()


class SocketPolicyClient:
    """Connects an AgentPolicy to a running SocketBridgeServer in an isolated thread or process."""

    def __init__(self, host: str, port: int, policy: AgentPolicy) -> None:
        self.host = host
        self.port = port
        self.policy = policy

    def serve_once(self, timeout_s: float = 10.0) -> None:
        with socket.create_connection((self.host, self.port), timeout=timeout_s) as sock:
            rfile = sock.makefile("rb")
            try:
                while True:
                    msg = _recv_json_line(rfile)
                    if msg is None:
                        break
                    msg_type = msg.get("type")
                    if msg_type == "reset":
                        self.policy.reset(str(msg.get("instruction", "")))
                    elif msg_type == "obs":
                        obs = AgentObservation.from_dict(msg["payload"])
                        act = self.policy.act(obs)
                        _send_json_line(sock, {"type": "action", "payload": act.to_dict()})
                    elif msg_type == "done":
                        break
            finally:
                rfile.close()


class SocketNonInvasiveBridge(AlgorithmBridge):
    """Convenience AlgorithmBridge running server and client in decoupled threads over loopback TCP."""

    def run_episode(
        self,
        backend: SimBackend,
        scenario: ScenarioConfig,
        policy: AgentPolicy,
        record_snapshots: bool = True,
    ) -> EpisodeTrajectory:
        server = SocketBridgeServer()
        host, port = server.address
        client = SocketPolicyClient(host, port, policy)
        client_thread = threading.Thread(target=client.serve_once, daemon=True)
        client_thread.start()
        try:
            return server.run_episode_with_remote(
                backend=backend,
                scenario=scenario,
                policy_name=policy.name,
                record_snapshots=record_snapshots,
            )
        finally:
            client_thread.join(timeout=2.0)
            server.close()
