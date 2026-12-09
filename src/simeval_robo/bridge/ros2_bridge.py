"""ROS2 non-invasive bridge for Linux/Docker deployments with rclpy.

Topics published by simulator bridge:
  - /joint_states (sensor_msgs/JointState)
  - /simeval/observation (std_msgs/String JSON contract)
  - /clock (rosgraph_msgs/Clock)
Topics subscribed by simulator bridge:
  - /simeval/control_cmd (std_msgs/String JSON ControlAction)
"""

from __future__ import annotations

import json
import threading
import time
from typing import Optional

from simeval_robo.backends import create_backend
from simeval_robo.core.types import ControlAction, ScenarioConfig


class ROS2UnavailableError(RuntimeError):
    """Raised when rclpy is not available in the current Python environment."""


def run_ros2_bridge_node(
    backend_name: str = "isaac_sim",
    scenario: Optional[ScenarioConfig] = None,
) -> None:
    try:
        import rclpy  # type: ignore
        from rclpy.node import Node  # type: ignore
        from sensor_msgs.msg import JointState  # type: ignore
        from std_msgs.msg import String  # type: ignore
        from rosgraph_msgs.msg import Clock  # type: ignore
    except ImportError as exc:
        raise ROS2UnavailableError(
            "rclpy is not installed. Run inside the ROS2 Humble Docker container "
            "(docker/docker-compose.yml) or use LocalNonInvasiveBridge / SocketNonInvasiveBridge."
        ) from exc

    class _SimEvalROS2Node(Node):
        def __init__(self) -> None:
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
            self._latest_cmd: Optional[ControlAction] = None
            self._obs = self.backend.reset(self.scenario)
            self.timer = self.create_timer(self.scenario.dt_ctrl, self._on_tick)

        def _on_cmd(self, msg: String) -> None:
            data = json.loads(msg.data)
            with self._lock:
                self._latest_cmd = ControlAction.from_dict(data)

        def _on_tick(self) -> None:
            with self._lock:
                cmd = self._latest_cmd
            if cmd is not None:
                self._obs = self.backend.step(cmd)

            obs_msg = String()
            obs_msg.data = json.dumps(self._obs.to_dict())
            self.obs_pub.publish(obs_msg)

            js = JointState()
            js.name = [f"joint_{i}" for i in range(1, 7)]
            js.position = list(self._obs.joint_positions)
            js.velocity = list(self._obs.joint_velocities)
            self.joint_pub.publish(js)

            clk = Clock()
            sec = int(self._obs.sim_time_s)
            nsec = int((self._obs.sim_time_s - sec) * 1e9)
            clk.clock.sec = sec
            clk.clock.nanosec = nsec
            self.clock_pub.publish(clk)

    rclpy.init()
    node = _SimEvalROS2Node()
    try:
        rclpy.spin(node)
    finally:
        node.backend.close()
        node.destroy_node()
        rclpy.shutdown()
