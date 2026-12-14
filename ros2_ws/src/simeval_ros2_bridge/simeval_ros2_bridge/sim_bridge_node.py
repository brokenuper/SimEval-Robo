"""ROS2 桥接节点命令行入口，直接调用 simeval_robo.bridge.ros2_bridge。"""


def main():
    from simeval_robo.bridge.ros2_bridge import run_ros2_bridge_node

    run_ros2_bridge_node()


if __name__ == "__main__":
    main()
