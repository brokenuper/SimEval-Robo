"""ROS2 bridge node entry point delegating to simeval_robo.bridge.ros2_bridge."""

def main() -> None:
    from simeval_robo.bridge.ros2_bridge import run_ros2_bridge_node
    run_ros2_bridge_node()


if __name__ == "__main__":
    main()
