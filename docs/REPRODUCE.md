# SimEval-Robo 复现指南

本文给出从零复现 SimEval-Robo 全部评测结果的操作步骤，覆盖三条路径：

- **本地无 GPU 路径**：`KinematicLocalBackend` + 进程内桥，几分钟内跑完标准集、失败集与压力集。
- **容器 + Isaac Sim 路径**：NVIDIA Isaac Sim 4.5.0 + ROS2 Humble，产出真实 RGB-D 关键帧。
- **真·非侵入式路径**：算法侧作为独立进程，通过 ROS2 话题与仿真端交互（另有进程内 TCP 回环桥用于协议验证）。

> 所有命令默认在**仓库根目录**执行（`cli.py`、测试与脚本中的 `configs/`、`outputs/` 均为相对路径）。
> 系统设计细节见 [ARCHITECTURE.md](ARCHITECTURE.md)。

---

## 0. 复现矩阵（先看这张表）

| 目标 | 命令要点 | 期望结果 | 产物目录 |
| :--- | :--- | :--- | :--- |
| 基线策略跑标准集 | `--suite pick_place_standard --policy baseline` | 3/3 PASS，综合分 ≥ 80，归因 `SUCCESS` | `outputs/repro_baseline/` |
| 缺陷策略跑标准集 | `--suite pick_place_standard --policy flawed` | 0/3 PASS，综合分 < 55，归因 `PREMATURE_GRASP` | `outputs/repro_flawed/` |
| 基线策略跑压力集 | `--suite pick_place_obstacle_stress --policy baseline` | 3/3 PASS，`collision_count == 0` | `outputs/repro_stress/` |
| 单元/集成测试 | `pytest -q` | 6 passed，2 skipped（缺 `rclpy` / `isaacsim`） | 无 |
| Isaac + ROS2 全链路 | `docker compose --profile agent up` | 3/3 PASS，约 95 分，生成关键帧 | `outputs/isaac_ros2_eval/` |
| Isaac 引擎冒烟 | 容器内 `simeval-python scripts/isaac_smoke_test.py` | `status: PASS`，`dof=9`，`rgb_std > 1` | `outputs/isaac_smoke/` |

---

## 1. 环境准备

### 1.1 通用要求

- Python **≥ 3.10**（使用了 `list[str]` / `dict[str, float]` 这类内置泛型写法）。
- 运行依赖仅 `numpy`、`PyYAML`；`pytest` 在 `dev` extra 中；`openai` 在 `ai` extra 中。
- 本地路径**不需要** GPU、Docker、ROS2。

### 1.2 安装

```bash
cd SimEval-Robo
python -m venv .venv
source .venv/bin/activate
pip install -e ".[ai,dev]"
```

安装后会提供 `simeval-run` 命令；未安装时可用等价写法 `python -m simeval_robo.runner.cli`。

### 1.3 命令行参数速查

| 参数 | 默认值 | 可选值 |
| :--- | :--- | :--- |
| `--suite` | `configs/scenarios/pick_place_standard.yaml` | 任意场景 YAML |
| `--policy` | `baseline` | `baseline` / `flawed` |
| `--backend` | 跟随 YAML 的 `default_backend` | `kinematic_local` / `isaac_sim` |
| `--bridge` | `local` | `local` / `socket` / `ros2` |
| `--ai-mode` | `auto` | `auto` / `llm_judge` / `heuristic_offline` |
| `--output-dir` | `outputs/latest` | 任意目录 |
| `--save-all` | 关闭 | 开启后保存所有回合轨迹（默认仅失败回合） |

> 做**可复现基线**时请固定 `--ai-mode heuristic_offline`，避免外部模型波动。

---

## 2. 本地最小闭环（无 GPU，推荐第一步）

### 2.1 基线策略 + 标准测试集

```bash
simeval-run \
  --suite configs/scenarios/pick_place_standard.yaml \
  --policy baseline \
  --backend kinematic_local \
  --bridge local \
  --ai-mode heuristic_offline \
  --output-dir outputs/repro_baseline
```

测试集展开为 **3 个回合**：`std_center_to_right`（seed 42、43）与 `std_far_reach_diagonal`（seed 101）。

期望：

- 终端 3 行 `[PASS]`；
- 综合分均 ≥ 80，归因 `SUCCESS`；
- 参考快照 `outputs/latest` 的平均分为 96.50。

### 2.2 缺陷策略 + 标准测试集（失败归因 + 自动录像）

```bash
simeval-run \
  --suite configs/scenarios/pick_place_standard.yaml \
  --policy flawed \
  --bridge local \
  --ai-mode heuristic_offline \
  --output-dir outputs/repro_flawed
```

期望：

- 3 行 `[FAIL]`，归因全部为 `PREMATURE_GRASP`，综合分 < 55（参考 20.45）；
- 自动生成 `outputs/repro_flawed/recordings/` 下 3 个 JSON 录像。

### 2.3 基线策略 + 障碍物压力集

```bash
simeval-run \
  --suite configs/scenarios/pick_place_obstacle_stress.yaml \
  --policy baseline \
  --bridge local \
  --ai-mode heuristic_offline \
  --output-dir outputs/repro_stress
```

测试集展开为 3 个回合：`obstacle_mid_table`（seed 7、8）与 `high_noise_perception_stress`（seed 99），
场景包含桌面障碍物、感知噪声（最高 18 mm）与 1 步控制延迟。

期望：3/3 PASS 且 `collision_count == 0`；参考快照 `outputs/demo_baseline` 的平均分为 96.31。

### 2.4 保存全部回合轨迹

默认只保存失败回合；需要留档全部数据时追加 `--save-all`：

```bash
simeval-run \
  --suite configs/scenarios/pick_place_standard.yaml \
  --policy baseline \
  --ai-mode heuristic_offline \
  --output-dir outputs/repro_all \
  --save-all
```

---

## 3. 从任意帧回放（问题场景复现）

录像文件包含每步观测、动作、物理真值与完整快照，可从任意步恢复并重放：

```python
import numpy as np
from simeval_robo.backends import create_backend
from simeval_robo.recorder import load_trajectory, replay_from_step

traj = load_trajectory("outputs/repro_flawed/recordings/00_std_center_to_right_seed42.json")
mid = len(traj.records) // 2
replayed = replay_from_step(create_backend("kinematic_local"), traj, start_step=mid)

print(replayed.task_success, replayed.terminated_reason)
print(np.allclose(
    replayed.records[-1].ground_truth.object_pos,
    traj.records[-1].ground_truth.object_pos,
    atol=1e-5,
))
```

`kinematic_local` 后端下最后一行应为 `True`（位姿级确定性复现）。

---

## 4. 测试门禁

```bash
pytest -q
```

本地无 ROS2 / Isaac 环境时的期望结果：**6 passed, 2 skipped**。

| 测试文件 | 断言要点 | 本地是否执行 |
| :--- | :--- | :--- |
| `test_kinematics_and_backend.py` | FK/IK 收敛、工具 +Z 朝下、障碍碰撞、快照确定性 | 是 |
| `test_bridges_and_replay.py` | 本地桥闭环、TCP 桥闭环、中段快照回放 `atol=1e-5` | 是 |
| `test_metrics_and_suite.py` | baseline ≥ 80 且全 SUCCESS；flawed < 55 且全 PREMATURE_GRASP；恰 3 条失败录像；压力集零碰撞 | 是 |
| `test_isaac_and_ros2_container.py` | ROS2 外部 agent 闭环（需 `rclpy`）；Isaac Franka 观测/相机/碰撞（需 `isaacsim`） | 否（自动 skip） |

> pytest 通过 `pythonpath = ["src"]` 直接运行源码（需 pytest ≥ 7.4，`dev` extra 已包含），无需先安装；
> 但 `simeval-run` 命令需要先 `pip install -e .`。

---

## 5. 容器 + Isaac Sim 4.5.0

### 5.1 前置条件

- NVIDIA GPU + 可用的 Container Toolkit；
- 可访问 `nvcr.io`（或预先导入镜像）与 Omniverse 资产源（冒烟测试需要下载 Franka 资产）；
- 镜像基于 `nvcr.io/nvidia/isaac-sim:4.5.0`，构建阶段会安装 ROS2 Humble 与 C++ 构建工具。

### 5.2 构建与运行

```bash
docker compose -f docker/docker-compose.yml build sim-eval
docker compose -f docker/docker-compose.yml run --rm sim-eval
```

`sim-eval` 的默认命令为：

```text
simeval-run --suite configs/scenarios/pick_place_standard.yaml \
            --backend isaac_sim --bridge ros2 \
            --output-dir outputs/isaac_ros2_eval
```

注意默认命令使用 **ROS2 桥**，需要同时启动算法容器（见第 6 节）。若只想跑内置基线策略，
覆盖命令即可：

```bash
docker compose -f docker/docker-compose.yml run --rm sim-eval \
  simeval-run --suite configs/scenarios/pick_place_standard.yaml \
  --backend isaac_sim --bridge local \
  --ai-mode heuristic_offline \
  --output-dir outputs/isaac_repro_baseline
```

压力集同理：

```bash
docker compose -f docker/docker-compose.yml run --rm sim-eval \
  simeval-run --suite configs/scenarios/pick_place_obstacle_stress.yaml \
  --backend isaac_sim --bridge local \
  --ai-mode heuristic_offline \
  --output-dir outputs/isaac_repro_stress
```

期望：3/3 PASS；Isaac 后端会在 `outputs/<dir>/keyframes/` 额外写出 3 张俯视 PNG。
参考快照：`outputs/isaac_ros2_eval` 平均 95.83，`outputs/isaac_stress_eval` 平均 79.96。

### 5.3 引擎冒烟测试

```bash
docker compose -f docker/docker-compose.yml run --rm sim-eval \
  simeval-python scripts/isaac_smoke_test.py
```

校验项：Franka 9 个关节、关节受控位移、俯视相机分辨率 `(480, 640)`、图像非全黑、步进帧率。

产物：`outputs/isaac_smoke/overhead_rgb.png` 与 `outputs/isaac_smoke/smoke_result.json`（`status: PASS`）。

### 5.4 弱网下的镜像获取

```bash
python3 scripts/fetch_oci_image.py \
  --out /data/isaac-oci \
  --image-name nvcr.io/nvidia/isaac-sim:4.5.0
```

支持 HTTP Range 断点续传、Bearer Token 自动刷新与 SHA-256 校验，结束时打印 `DOWNLOAD_COMPLETE <out_dir>`。
脚本只负责下载并生成 OCI 布局目录（含 `oci-layout`、`index.json`、`manifest.json`），**不会自动导入镜像**；
请按本地 Docker 版本用 `docker load -i <out_dir>`（或 `ctr images import` 对应 OCI 目录）导入。

---

## 6. 真·非侵入式：ROS2 独立算法进程

算法侧进程只使用 `AgentObservation` 与 `ControlAction`，不导入仿真后端。两侧必须使用相同的 `ROS_DOMAIN_ID`。

### 6.1 话题约定

| 话题 | 方向 | 类型 | 用途 |
| :--- | :--- | :--- | :--- |
| `/simeval/observation` | 仿真 → 算法 | `std_msgs/String` | 观测帧 JSON（含 `episode_id`） |
| `/simeval/control_cmd` | 算法 → 仿真 | `std_msgs/String` | 控制指令 JSON（含 `seq_id`） |
| `/simeval/event` | 仿真 → 算法 | `std_msgs/String` | 回合生命周期（reset / done） |
| `/joint_states` | 仿真 → 外部 | `sensor_msgs/JointState` | 关节状态镜像 |
| `/clock` | 仿真 → 外部 | `rosgraph_msgs/Clock` | 仿真时钟 |

### 6.2 双终端复现

```bash
# 终端 1：算法侧（先启动，常驻等待）
export ROS_DOMAIN_ID=42
python3 -m simeval_robo.policies.cli_agent --bridge ros2 --policy baseline --max-episodes 1
```

```bash
# 终端 2：仿真侧（会等待算法节点上线，默认 30s 超时）
export ROS_DOMAIN_ID=42
simeval-run \
  --suite configs/scenarios/pick_place_standard.yaml \
  --backend kinematic_local --bridge ros2 \
  --ai-mode heuristic_offline \
  --output-dir outputs/repro_ros2
```

期望：算法进程完成 1 个回合后以退出码 0 结束，报告归因 `SUCCESS`，`policy_name` 为 `baseline_ik_pick_place`。
锁步模式下单步等待上限 5 s；异步实时模式下超时按零阶保持上一帧指令。

### 6.3 容器内一键双容器

```bash
docker compose -f docker/docker-compose.yml --profile agent up
```

- `sim-eval`：Isaac Sim + ROS2 桥，输出到 `outputs/isaac_ros2_eval`；
- `agent-policy`：`ros:humble-ros-base`，运行 `cli_agent --bridge ros2 --policy baseline --idle-timeout 8.0`。

`agent-policy` 位于 `agent` profile 下；`sim-eval` 无 profile，因此 `up` 会同时启动两者。

### 6.4 C++17 端侧示例

```bash
cmake -S cpp_bridge -B build/cpp
cmake --build build/cpp -j
./build/cpp/example_agent
```

容器内已构建并软链为 `simeval-cpp-agent`。该示例演示「观测环形缓冲 + 控制消息生成」的端侧写法，
本身是离线桩，不建立网络连接。

---

## 7. 可选：LLM / VLM 评审

```bash
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=...   # 可选，指向 OpenAI 兼容网关
pip install -e ".[ai]"
simeval-run --ai-mode llm_judge --output-dir outputs/repro_llm
```

- `--ai-mode auto`：**存在** `OPENAI_API_KEY` 时走 LLM，否则走离线启发式；
- `--ai-mode llm_judge`：强制调用外部模型，失败时打印告警并回退离线；
- 离线模式（`heuristic_offline`）输出结构与在线模式一致，适合 CI 与回归。

---

## 8. 产物说明

| 路径 | 内容 |
| :--- | :--- |
| `evaluation_report.json` | 机器可读：每个回合的物理指标、AI 评分、归因分类、综合分 |
| `evaluation_report.md` | 人工可读：成功率、平均分、分用例明细表、诊断与改进建议 |
| `recordings/NN_<scenario>_seed<seed>.json` | 飞行记录仪轨迹（默认仅失败回合，`--save-all` 全量） |
| `keyframes/NN_<scenario>_seed<seed>.png` | 回合结束俯视 RGB 关键帧（仅 `isaac_sim` 后端） |

综合分由 Layer 1 物理指标与 Layer 2 AI 评分加权得到；归因分类取值包括
`SUCCESS`、`PERCEPTION_OFFSET`、`PREMATURE_GRASP`、`COLLISION_APPROACH`、`SLIP_DROP`、
`KINEMATIC_UNREACHABLE`、`TIMEOUT_OSCILLATION`。

---

## 9. 金标准对照（仓库内已有快照）

| 目录 | 实际测试集 | 成功率 | 平均综合分 | 备注 |
| :--- | :--- | :---: | :---: | :--- |
| `outputs/latest` | `pick_place_standard_v1` | 3/3 | 96.50 | 本地基线 |
| `outputs/demo_baseline` | **`pick_place_obstacle_stress_v1`** | 3/3 | 96.31 | 目录名易误认为标准集 |
| `outputs/demo_flawed` | `pick_place_standard_v1` | 0/3 | 20.45 | 含 3 条失败录像 |
| `outputs/isaac_ros2_eval` | `pick_place_standard_v1` | 3/3 | 95.83 | Isaac + ROS2，含关键帧与录像 |
| `outputs/isaac_stress_eval` | `pick_place_obstacle_stress_v1` | 3/3 | 79.96 | Isaac 压力集，含关键帧 |
| `outputs/isaac_smoke` | — | — | — | `status: PASS`，`dof=9`，`rgb_std=10.769` |

> 分数为参考值，随 numpy / Isaac Sim 版本可能存在微小差异；**硬门禁以 `pytest` 断言为准**。

---

## 10. 已知限制与易错点

1. **必须在仓库根目录执行**：`--suite`、`--output-dir`、测试内路径均为相对路径。
2. **`SIMEVAL_BACKEND` / `SIMEVAL_BRIDGE` 环境变量不生效**：`docker-compose.yml` 虽然声明了它们，
   但代码中无任何读取；后端与桥只由命令行参数决定。
3. **`ros2_ws` 未在镜像中 colcon 构建**：`entrypoint.sh` 的 `ros2_ws/install` source 分支不会触发；
   如需 `sim_bridge_node` 控制台脚本，请自行 `colcon build`。
4. **`--bridge` 不接受 `tcp`**：仅 `local` / `socket` / `ros2`；`tcp` 别名只在 API 层的 `create_bridge` 可用。
5. **`socket` 桥是进程内回环**：服务端绑定临时端口（`port=0`）并由同进程客户端连接，
   没有独立的固定端口 server 入口，不能用于“两个容器经 9000 端口对接”的场景。
6. **`assets/urdf` 与 `assets/usd` 运行期未被加载**：Isaac 后端直接使用内置 Franka 资产，
   这两个文件目前仅随镜像打包。
7. **Isaac 后端默认 `headless=True`**：compose 挂载了 `DISPLAY`，但默认运行不开 GUI。
8. **关键帧只有 Isaac 后端产出**：本地 `kinematic_local` 不会生成 `keyframes/`。
9. **录像默认只存失败回合**：需要全量留档时加 `--save-all`。
10. **`--ai-mode auto` 依赖环境变量**：没有 `OPENAI_API_KEY` 时自动使用离线启发式；
    使用 LLM 模式还需安装 `ai` extra。
11. **Isaac Sim 关闭可能直接结束进程**：报告与录像在 `backend.close()` 之前写出，
    不要调整 `suite_runner` 中「先写报告再关后端」的顺序。
12. **冒烟测试需联网获取资产**：`get_assets_root_path()` 失败会直接断言失败，且必须在 Isaac Python 环境运行。
13. **compose 默认命令写死标准集**：要跑压力集请覆盖命令（见 5.2）。
14. **`outputs/demo_baseline` 不是标准集结果**：其报告头为 `pick_place_obstacle_stress_v1`。

---

## 11. 一次完整回归的最短清单

```bash
# 1) 安装
pip install -e ".[ai,dev]"

# 2) 单元/集成测试
pytest -q

# 3) 三条本地评测
simeval-run --suite configs/scenarios/pick_place_standard.yaml --policy baseline \
  --ai-mode heuristic_offline --output-dir outputs/repro_baseline
simeval-run --suite configs/scenarios/pick_place_standard.yaml --policy flawed \
  --ai-mode heuristic_offline --output-dir outputs/repro_flawed
simeval-run --suite configs/scenarios/pick_place_obstacle_stress.yaml --policy baseline \
  --ai-mode heuristic_offline --output-dir outputs/repro_stress

# 4) 容器内 Isaac（需 GPU）
docker compose -f docker/docker-compose.yml run --rm sim-eval
```

对照第 0 节与第 9 节的期望值即可判断复现是否成功。
