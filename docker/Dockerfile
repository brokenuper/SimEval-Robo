# SimEval-Robo Production Container (Linux + NVIDIA Isaac Sim 4.5.0 + ROS2 Humble)
# Usage:
#   docker compose -f docker/docker-compose.yml build sim-eval
#   docker compose -f docker/docker-compose.yml run --rm sim-eval

FROM nvcr.io/nvidia/isaac-sim:4.5.0

USER root

ENV DEBIAN_FRONTEND=noninteractive
ENV ROS_DISTRO=humble
ENV ISAAC_SIM_PYTHON=/isaac-sim/python.sh
ENV ACCEPT_EULA=Y
ENV PRIVACY_CONSENT=Y
ENV PYTHONUNBUFFERED=1

# Install ROS2 Humble base & C++ build utilities (use TUNA mirror for fast, reliable apt in CN)
RUN sed -i 's|http://archive.ubuntu.com/ubuntu|http://mirrors.tuna.tsinghua.edu.cn/ubuntu|g; s|http://security.ubuntu.com/ubuntu|http://mirrors.tuna.tsinghua.edu.cn/ubuntu|g' /etc/apt/sources.list \
    && apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    gnupg2 \
    lsb-release \
    software-properties-common \
    build-essential \
    cmake \
    git \
    python3-pip \
    && curl -fsSL https://mirrors.tuna.tsinghua.edu.cn/rosdistro/ros.key \
       -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] https://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu jammy main" \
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
COPY scripts/ ./scripts/
COPY docker/entrypoint.sh /entrypoint.sh

RUN chmod +x /entrypoint.sh \
    && ${ISAAC_SIM_PYTHON} -m pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -e ".[ai,dev]" pillow

# Expose Isaac Sim Python & simeval-run CLI on PATH
RUN printf '#!/usr/bin/env bash\nexec /isaac-sim/python.sh -m simeval_robo.runner.cli "$@"\n' > /usr/local/bin/simeval-run \
    && printf '#!/usr/bin/env bash\nexec /isaac-sim/python.sh "$@"\n' > /usr/local/bin/simeval-python \
    && chmod +x /usr/local/bin/simeval-run /usr/local/bin/simeval-python

# Build C++ non-invasive bridge outside /workspace so host bind-mounts do not shadow it
RUN cmake -S cpp_bridge -B /opt/simeval_cpp_build \
    && cmake --build /opt/simeval_cpp_build -j"$(nproc)" \
    && ln -sf /opt/simeval_cpp_build/example_agent /usr/local/bin/simeval-cpp-agent

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
