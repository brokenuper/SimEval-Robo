"""ROS2 非侵入式通信桥与外部策略代理节点（面向 Linux / Docker ROS2 Humble 环境）。

仿真侧发布的话题：
  - /clock (rosgraph_msgs/Clock)：仿真时间戳
  - /joint_states (sensor_msgs/JointState)：机械臂关节角与速度（自动适配 6-DoF / 7-DoF）
  - /simeval/event (std_msgs/String)：回合生命周期事件（reset / done JSON）
  - /simeval/observation (std_msgs/String)：观测帧 JSON（含 episode_id 与 obs）
仿真侧订阅的话题：
  - /simeval/control_cmd (std_msgs/String)：外部算法返回的控制指令 JSON
"""

import json
import threading
import time

from simeval_robo.backends import create_backend
from simeval_robo.bridge.base import AlgorithmBridge, check_episode_completion
from simeval_robo.core.types import (
    AgentObservation,
    ControlAction,
    ControlMode,
    EpisodeTrajectory,
    ScenarioConfig,
    StepRecord,
    SyncMode,
)


class ROS2UnavailableError(RuntimeError):
    """当前 Python 环境未安装 rclpy 时抛出的异常。"""


def _import_ros2():
    """延迟导入 rclpy 及标准消息类型，无 ROS2 环境下给出明确提示。"""
    try:
        import rclpy
        from rclpy.node import Node
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String
    except ImportError as exc:
        raise ROS2UnavailableError(
            "未检测到 rclpy，请在 ROS2 Humble Docker 容器（docker/docker-compose.yml）中运行，"
            "或改用 LocalNonInvasiveBridge / SocketNonInvasiveBridge。"
        ) from exc
    return rclpy, Node, Clock, JointState, String


class ROS2NonInvasiveBridge(AlgorithmBridge):
    """基于 ROS2 话题的非侵入式评测通信桥，支持 Lock-step 锁步与异步实时模式。"""

    def __init__(self, connect_timeout_s=30.0, step_timeout_s=5.0, control_timeout_ms=100.0):
        self.connect_timeout_s = connect_timeout_s
        self.step_timeout_s = step_timeout_s
        self.control_timeout_ms = control_timeout_ms

        self._rclpy = None
        self._Clock = None
        self._JointState = None
        self._String = None
        self._node = None
        self._owns_rclpy = False
        self._episode_id = 0

        self._obs_pub = None
        self._event_pub = None
        self._joint_pub = None
        self._clock_pub = None
        self._cmd_sub = None
        self._latest_reply = None

    def _ensure_node(self):
        """懒加载初始化 ROS2 节点与话题发布/订阅句柄（多回合复用同一节点）。"""
        if self._node is not None:
            return
        rclpy, Node, Clock, JointState, String = _import_ros2()
        self._rclpy = rclpy
        self._Clock = Clock
        self._JointState = JointState
        self._String = String

        if not rclpy.ok():
            rclpy.init()
            self._owns_rclpy = True

        self._node = Node("simeval_ros2_bridge_runner")
        self._obs_pub = self._node.create_publisher(String, "/simeval/observation", 10)
        self._event_pub = self._node.create_publisher(String, "/simeval/event", 10)
        self._joint_pub = self._node.create_publisher(JointState, "/joint_states", 10)
        self._clock_pub = self._node.create_publisher(Clock, "/clock", 10)
        self._cmd_sub = self._node.create_subscription(String, "/simeval/control_cmd", self._on_cmd, 10)

    def _on_cmd(self, msg):
        """接收外部 ROS2 策略节点回传的 JSON 控制指令。"""
        try:
            data = json.loads(msg.data)
        except Exception as exc:
            print(f"[ROS2Bridge] 解析 /simeval/control_cmd 失败: {exc}")
            return
        self._latest_reply = data

    def _wait_for_agent_peer(self):
        """等待外部 ROS2 算法节点完成 DDS 端点发现，避免首帧观测丢失。"""
        deadline = time.monotonic() + self.connect_timeout_s
        while time.monotonic() < deadline:
            self._rclpy.spin_once(self._node, timeout_sec=0.05)
            has_obs_sub = self._obs_pub.get_subscription_count() > 0
            has_cmd_pub = self._node.count_publishers("/simeval/control_cmd") > 0
            if has_obs_sub and has_cmd_pub:
                return
        raise TimeoutError(
            f"在 {self.connect_timeout_s:.1f}s 内未发现外部 ROS2 算法节点（/simeval/observation & /simeval/control_cmd）。"
        )

    def _publish_event(self, payload):
        msg = self._String()
        msg.data = json.dumps(payload, ensure_ascii=False)
        self._event_pub.publish(msg)

    def _publish_observation(self, episode_id, obs):
        """同步发布仿真时钟、关节状态与 JSON 观测帧。"""
        clk = self._Clock()
        sec = int(obs.sim_time_s)
        clk.clock.sec = sec
        clk.clock.nanosec = int((obs.sim_time_s - sec) * 1e9)
        self._clock_pub.publish(clk)

        js = self._JointState()
        js.name = [f"joint_{i + 1}" for i in range(len(obs.joint_positions))]
        js.position = list(obs.joint_positions)
        js.velocity = list(obs.joint_velocities)
        self._joint_pub.publish(js)

        obs_msg = self._String()
        obs_msg.data = json.dumps({"episode_id": episode_id, "obs": obs.to_dict()}, ensure_ascii=False)
        self._obs_pub.publish(obs_msg)

    def _wait_for_action(self, episode_id, obs, sync_mode, last_action, step_idx):
        """按同步模式等待对应 seq_id 的控制指令，返回 (ControlAction, policy_name, timed_out)。"""
        timeout_s = self.step_timeout_s if sync_mode == SyncMode.LOCKSTEP else (self.control_timeout_ms / 1000.0)
        start = time.monotonic()
        deadline = start + timeout_s
        republished = False

        while time.monotonic() < deadline:
            self._rclpy.spin_once(self._node, timeout_sec=0.005)
            reply = self._latest_reply
            if reply is not None and reply.get("episode_id") == episode_id:
                act_data = reply.get("action")
                if act_data is not None and act_data.get("seq_id") == obs.seq_id:
                    self._latest_reply = None
                    return ControlAction.from_dict(act_data), reply.get("policy_name"), False

            # 锁步模式下若 0.4s 仍未收到回复，补发一次观测以防 DDS 初始 UDP 丢包
            if sync_mode == SyncMode.LOCKSTEP and (not republished) and (time.monotonic() - start > 0.4):
                if step_idx == 0:
                    self._publish_event({"type": "reset", "episode_id": episode_id, "instruction": obs.instruction})
                self._publish_observation(episode_id, obs)
                republished = True

        # 异步实时模式超时时按零阶保持（ZOH）复用上一帧动作
        if sync_mode == SyncMode.ASYNC_REALTIME:
            if last_action is not None:
                hold = ControlAction(
                    seq_id=obs.seq_id,
                    mode=last_action.mode,
                    target_joints=last_action.target_joints,
                    target_eef_pos=last_action.target_eef_pos,
                    target_eef_rpy=last_action.target_eef_rpy,
                    gripper_target=last_action.gripper_target,
                )
            else:
                hold = ControlAction(
                    seq_id=obs.seq_id,
                    mode=ControlMode.EEF_POSE,
                    target_eef_pos=list(obs.eef_pos),
                    target_eef_rpy=list(obs.eef_rpy),
                    gripper_target=obs.gripper_opening,
                )
            return hold, None, False

        return None, None, True

    def run_episode(self, backend, scenario, policy=None, record_snapshots=True):
        """通过 ROS2 话题与外部算法容器完成单回合闭环评测。"""
        self._ensure_node()
        self._wait_for_agent_peer()

        self._episode_id += 1
        ep_id = self._episode_id
        self._latest_reply = None

        obs = backend.reset(scenario)
        self._publish_event({"type": "reset", "episode_id": ep_id, "instruction": scenario.instruction})
        self._rclpy.spin_once(self._node, timeout_sec=0.05)

        default_name = policy.name if policy is not None else "ros2_external_policy"
        trajectory = EpisodeTrajectory(
            scenario=scenario,
            backend_name=backend.name,
            policy_name=default_name,
        )

        stable_counter = 0
        last_action = None
        timed_out = False

        for step_idx in range(scenario.max_episode_steps):
            t0 = time.perf_counter_ns()
            self._publish_observation(ep_id, obs)
            action, remote_name, is_timeout = self._wait_for_action(
                ep_id, obs, scenario.sync_mode, last_action, step_idx
            )
            t1 = time.perf_counter_ns()

            if is_timeout or action is None:
                trajectory.terminated_reason = "ros2_cmd_timeout"
                timed_out = True
                break

            if remote_name:
                trajectory.policy_name = remote_name
            last_action = action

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

        if not trajectory.task_success and not timed_out:
            trajectory.terminated_reason = "max_steps"

        self._publish_event({"type": "done", "episode_id": ep_id, "task_success": trajectory.task_success})
        self._rclpy.spin_once(self._node, timeout_sec=0.05)
        return trajectory

    def close(self):
        """销毁 ROS2 节点并按需关闭 rclpy 上下文（应在仿真器关闭前调用）。"""
        if self._node is not None:
            self._node.destroy_node()
            self._node = None
        if self._owns_rclpy and self._rclpy is not None and self._rclpy.ok():
            self._rclpy.shutdown()
            self._owns_rclpy = False


def run_ros2_policy_agent(policy, max_episodes=0, idle_timeout_s=0.0):
    """运行独立的 ROS2 策略代理节点：订阅观测与事件话题并发布控制指令。

    参数：
      - max_episodes > 0：完成指定回合数后自动退出（适合自动化测试）；0 表示常驻。
      - idle_timeout_s > 0：至少完成 1 个回合后，若持续空闲超过该秒数则自动退出（适合批量评测容器）。
    """
    rclpy, Node, _, _, String = _import_ros2()
    owns_rclpy = False
    if not rclpy.ok():
        rclpy.init()
        owns_rclpy = True

    state = {
        "active_episode_id": -1,
        "completed_episodes": 0,
        "last_msg_time": time.monotonic(),
    }

    node = Node("simeval_ros2_policy_agent")
    cmd_pub = node.create_publisher(String, "/simeval/control_cmd", 10)

    def _on_event(msg):
        state["last_msg_time"] = time.monotonic()
        try:
            data = json.loads(msg.data)
        except Exception as exc:
            print(f"[ROS2Agent] 解析 /simeval/event 失败: {exc}")
            return
        ev_type = data.get("type")
        ep_id = data.get("episode_id", -1)
        if ev_type == "reset":
            policy.reset(data.get("instruction", ""))
            state["active_episode_id"] = ep_id
        elif ev_type == "done":
            state["completed_episodes"] += 1

    def _on_obs(msg):
        state["last_msg_time"] = time.monotonic()
        try:
            data = json.loads(msg.data)
        except Exception as exc:
            print(f"[ROS2Agent] 解析 /simeval/observation 失败: {exc}")
            return
        ep_id = data.get("episode_id", 0)
        obs = AgentObservation.from_dict(data["obs"])

        # 若因 DDS 乱序先收到新回合观测而未收到 reset 事件，自动触发策略重置
        if ep_id != state["active_episode_id"]:
            policy.reset(obs.instruction)
            state["active_episode_id"] = ep_id

        action = policy.act(obs)
        reply = String()
        reply.data = json.dumps(
            {"episode_id": ep_id, "policy_name": policy.name, "action": action.to_dict()},
            ensure_ascii=False,
        )
        cmd_pub.publish(reply)

    node.create_subscription(String, "/simeval/event", _on_event, 10)
    node.create_subscription(String, "/simeval/observation", _on_obs, 10)

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            if max_episodes > 0 and state["completed_episodes"] >= max_episodes:
                break
            if (
                idle_timeout_s > 0.0
                and state["completed_episodes"] > 0
                and (time.monotonic() - state["last_msg_time"]) > idle_timeout_s
            ):
                break
    finally:
        node.destroy_node()
        if owns_rclpy and rclpy.ok():
            rclpy.shutdown()


def run_ros2_bridge_node(backend_name="isaac_sim", scenario=None):
    """独立常驻 ROS2 仿真桥接节点入口（供 ros2_ws 包直接启动交互式仿真）。"""
    rclpy, Node, Clock, JointState, String = _import_ros2()

    class _SimEvalROS2Node(Node):
        def __init__(self):
            super().__init__("simeval_ros2_bridge")
            self.backend = create_backend(backend_name)
            self.scenario = scenario or ScenarioConfig(
                name="ros2_live_session",
                instruction="Pick up the target object and place it on the goal zone.",
            )
            self.obs_pub = self.create_publisher(String, "/simeval/observation", 10)
            self.joint_pub = self.create_publisher(JointState, "/joint_states", 10)
            self.clock_pub = self.create_publisher(Clock, "/clock", 10)
            self.cmd_sub = self.create_subscription(String, "/simeval/control_cmd", self._on_cmd, 10)

            self._lock = threading.Lock()
            self._latest_cmd = None
            self._obs = self.backend.reset(self.scenario)
            self.timer = self.create_timer(self.scenario.dt_ctrl, self._on_tick)

        def _on_cmd(self, msg):
            data = json.loads(msg.data)
            action_payload = data.get("action", data)
            with self._lock:
                self._latest_cmd = ControlAction.from_dict(action_payload)

        def _on_tick(self):
            with self._lock:
                cmd = self._latest_cmd
            if cmd is not None:
                self._obs = self.backend.step(cmd)

            obs_msg = String()
            obs_msg.data = json.dumps({"episode_id": 1, "obs": self._obs.to_dict()}, ensure_ascii=False)
            self.obs_pub.publish(obs_msg)

            js = JointState()
            js.name = [f"joint_{i + 1}" for i in range(len(self._obs.joint_positions))]
            js.position = list(self._obs.joint_positions)
            js.velocity = list(self._obs.joint_velocities)
            self.joint_pub.publish(js)

            clk = Clock()
            sec = int(self._obs.sim_time_s)
            clk.clock.sec = sec
            clk.clock.nanosec = int((self._obs.sim_time_s - sec) * 1e9)
            self.clock_pub.publish(clk)

    rclpy.init()
    node = _SimEvalROS2Node()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
        node.backend.close()
