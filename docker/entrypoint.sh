#!/usr/bin/env bash
set -euo pipefail

if [ -f "/opt/ros/${ROS_DISTRO:-humble}/setup.bash" ]; then
    set +u
    # shellcheck disable=SC1090
    source "/opt/ros/${ROS_DISTRO:-humble}/setup.bash"
    set -u
fi

if [ -f "/workspace/simeval_robo/ros2_ws/install/setup.bash" ]; then
    set +u
    # shellcheck disable=SC1091
    source "/workspace/simeval_robo/ros2_ws/install/setup.bash"
    set -u
fi

exec "$@"
