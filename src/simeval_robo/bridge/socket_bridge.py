"""跨进程 TCP JSON-Lines 通信桥：用于将独立算法进程（Python/C++ 等）非侵入式接入仿真端。"""

import json
import socket
import threading
import time

from simeval_robo.bridge.base import AlgorithmBridge, check_episode_completion
from simeval_robo.core.types import (
    AgentObservation,
    ControlAction,
    EpisodeTrajectory,
    StepRecord,
)


def _send_json_line(conn, payload):
    """以换行符分隔发送一条 JSON 消息。"""
    data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    conn.sendall(data)


def _recv_json_line(file_obj):
    """读取一行 JSON 消息；对端关闭连接时返回 None。"""
    line = file_obj.readline()
    if not line:
        return None
    return json.loads(line.decode("utf-8"))


class SocketBridgeServer:
    """仿真端 TCP 服务端：监听外部策略客户端接入并驱动单回合闭环。"""

    def __init__(self, host="127.0.0.1", port=0):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(1)
        self.address = self._sock.getsockname()

    def run_episode_with_remote(
        self,
        backend,
        scenario,
        policy_name="remote_tcp_policy",
        record_snapshots=True,
        accept_timeout_s=10.0,
    ):
        """等待远程策略进程连入并完成一回合观测-动作交互。"""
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
            disconnected = False

            for step_idx in range(scenario.max_episode_steps):
                t0 = time.perf_counter_ns()
                _send_json_line(conn, {"type": "obs", "payload": obs.to_dict()})
                reply = _recv_json_line(rfile)
                t1 = time.perf_counter_ns()

                if reply is None or reply.get("type") != "action":
                    trajectory.terminated_reason = "remote_disconnected"
                    disconnected = True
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

            if not trajectory.task_success and not disconnected:
                trajectory.terminated_reason = "max_steps"

            _send_json_line(conn, {"type": "done", "task_success": trajectory.task_success})
            return trajectory
        finally:
            rfile.close()
            conn.close()

    def close(self):
        self._sock.close()


class SocketPolicyClient:
    """策略端 TCP 客户端：在独立进程或线程中连接 SocketBridgeServer 响应观测。"""

    def __init__(self, host, port, policy):
        self.host = host
        self.port = port
        self.policy = policy

    def serve_once(self, timeout_s=10.0):
        """建立一次连接并持续响应 reset / obs / done 消息直至回合结束。"""
        with socket.create_connection((self.host, self.port), timeout=timeout_s) as sock:
            rfile = sock.makefile("rb")
            try:
                while True:
                    msg = _recv_json_line(rfile)
                    if msg is None:
                        break
                    msg_type = msg.get("type")
                    if msg_type == "reset":
                        self.policy.reset(msg.get("instruction", ""))
                    elif msg_type == "obs":
                        obs = AgentObservation.from_dict(msg["payload"])
                        act = self.policy.act(obs)
                        _send_json_line(sock, {"type": "action", "payload": act.to_dict()})
                    elif msg_type == "done":
                        break
            finally:
                rfile.close()


class SocketNonInvasiveBridge(AlgorithmBridge):
    """便捷封装：在本地回环 TCP 上分别以服务端和客户端线程跑通跨进程协议。"""

    def run_episode(self, backend, scenario, policy, record_snapshots=True):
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
