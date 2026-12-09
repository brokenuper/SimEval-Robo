#!/usr/bin/env bash
set -euo pipefail

if [ -f "/opt/ros/${ROS_DISTRO:-humble}/setup.bash" ]; then
    # shellcheck disable=SC1090
    source "/opt/ros/${ROS_DISTRO:-humble}/setup.bash"
fi

if [ -f "/workspace/simeval_robo/ros2_ws/install/setup.bash" ]; then
    # shellcheck disable=SC1091
    source "/workspace/simeval_robo/ros2_ws/install/setup.bash"
fi

exec "$@"
