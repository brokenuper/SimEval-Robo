# SimEval-Robo Production Container (Linux + NVIDIA Isaac Sim + ROS2 Humble)
# Usage:
#   docker compose -f docker/docker-compose.yml build
#   docker compose -f docker/docker-compose.yml up

FROM nvcr.io/nvidia/isaac-sim:4.2.0

ENV DEBIAN_FRONTEND=noninteractive
ENV ROS_DISTRO=humble
ENV ISAAC_SIM_PYTHON=/isaac-sim/python.sh

# Install ROS2 Humble base & development utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    gnupg2 \
    lsb-release \
    software-properties-common \
    build-essential \
    cmake \
    git \
    python3-pip \
    && curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
       -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu jammy main" \
       > /etc/apt/sources.list.d/ros2.list \
    && apt-get update && apt-get install -y --no-install-recommends \
       ros-humble-ros-base \
       ros-humble-sensor-msgs \
       ros-humble-geometry-msgs \
       ros-humble-std-msgs \
       ros-humble-rosgraph-msgs \
       python3-colcon-common-extensions \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/simeval_robo
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY assets/ ./assets/
COPY configs/ ./configs/
COPY ros2_ws/ ./ros2_ws/
COPY cpp_bridge/ ./cpp_bridge/
COPY docker/entrypoint.sh /entrypoint.sh

RUN chmod +x /entrypoint.sh \
    && ${ISAAC_SIM_PYTHON} -m pip install --no-cache-dir -e ".[ai,dev]"

# Build C++ non-invasive bridge example
RUN cmake -S cpp_bridge -B cpp_bridge/build && cmake --build cpp_bridge/build -j$(nproc)

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
