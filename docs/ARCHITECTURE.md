# SimEval-Robo 系统架构设计文档

> 面向具身智能与机械臂操作场景的 **非侵入式闭环仿真与 AI 混合评测系统**  
> 目标运行时：Linux / Docker + NVIDIA Isaac Sim + ROS2 Humble/Jazzy（含无 GPU 环境的本地轻量级运动学兼容后端，支持全流程单元测试与闭环验证）

---

## 1. 设计目标与核心问题

传统机器人仿真测试通常存在三大痛点：
1. **侵入式耦合**：算法代码直接调用仿真器 API（如 `world.step()`、`omni.isaac.*`），导致算法在“仿真环境”和“真机端侧系统”之间存在两套代码路径，无法验证端侧真实通信、时序延迟与调度行为。
2. **评测维度单一**：仅统计二值化的“最终是否成功（Success/Fail）”，缺乏对轨迹平滑度、接近策略合理性、通信实时性以及**失败根因语义归因**的精细度量。
3. **问题场景难复现**：偶然出现的碰撞、抓偏或控制震荡难以精确回放与批量回归。

**SimEval-Robo** 通过四层解耦架构解决上述问题：

```text
+-----------------------------------------------------------------------------+
|                        5. 评测编排与报告层 (Runner & Reporter)                 |
|  - YAML 用例加载 / 域随机化采样 / 批量调度 / 失败归因汇总 / Markdown & JSON 报告  |
+-----------------------------------------------------------------------------+
                                      ^
                                      | Trajectory + Keyframes + Event Log
+-----------------------------------------------------------------------------+
|                      4. AI + 物理混合评测引擎 (Metrics Engine)                |
|  [Layer 1: 物理与控制确定性指标]             [Layer 2: AI 语义与归因评测器]        |
|  - Task Success / Grasp Stability         - VLM/LLM 关键帧与轨迹行为评分       |
|  - Jerk 平滑度 / 路径效率 / 碰撞检测          - 失败根因自动分类 (Taxonomy)       |
|  - 控制延迟 / 丢包 / 关节限位违例             - 综合 Rubric 加权评分              |
+-----------------------------------------------------------------------------+
                                      ^
                                      | Observation / Action / SimClock / Snapshot
+-----------------------------------------------------------------------------+
|                 3. 非侵入式算法交互层 (Non-Invasive Algorithm Bridge)          |
|  - 对接模式 A: ROS2Bridge (rclpy / Topic & Clock，零侵入对接真实端侧算法)      |
|  - 对接模式 B: SocketRpcBridge (跨进程 TCP JSON-RPC / 共享状态协议，无 ROS 兼容) |
|  - C++ 轻量级端侧接入示例 (cpp_bridge: 确定性环缓冲与控制消息适配)               |
|  - 时序控制: Lock-step 确定性步进 / Real-time 异步延迟与抖动注入                 |
+-----------------------------------------------------------------------------+
                                      ^
                                      | SimBackend Contract
+-----------------------------------------------------------------------------+
|                      2. 仿真后端适配层 (Simulation Backends)                  |
|  - IsaacSimBackend (生产环境: NVIDIA Isaac Sim USD + Articulation + Camera)   |
|  - KinematicLocalBackend (本地兼容: 纯 Python 6-DoF 正逆运动学 + 简易刚体抓取)  |
|  - Deterministic Flight Recorder (全状态快照录制与问题场景一键复现)              |
+-----------------------------------------------------------------------------+
                                      ^
                                      | URDF / USD / Sensor Config
+-----------------------------------------------------------------------------+
|                         1. 资产与场景定义层 (Assets & Scenarios)               |
|  - 6-DoF 机械臂 URDF 本体模型 + USD 场景规范 + RGB-D 相机内外参                  |
|  - Pick & Place 任务场景声明式 YAML (目标物、干扰物、噪声、域随机化配置)          |
+-----------------------------------------------------------------------------+
```

---

## 2. 核心接口契约

### 2.1 仿真后端接口 (`SimBackend`)

所有仿真后端（Isaac Sim 或本地轻量级后端）严格遵循统一接口，屏蔽底层物理引擎差异：

- `reset(seed: int, scenario_config: ScenarioConfig) -> SimObservation`
- `step(action: ControlAction) -> StepResult`（包含观测、物理真值 `GroundTruthState`、碰撞/事件标志）
- `get_observation() -> SimObservation`（联合关节角/速度、末端位姿、夹爪状态、RGB/Depth 帧与相机内参）
- `export_snapshot() -> Dict[str, Any]` / `restore_snapshot(snapshot)`（用于问题场景关键帧复现）

### 2.2 非侵入式算法交互协议 (`AlgorithmBridge` & `AgentPolicy`)

算法侧（**Algorithm Under Test, AUT**）仅与标准化的**观测帧**和**控制指令**交互，完全不接触 `SimBackend` 实例：

- **观测输入 (`AgentObservation`)**：
  - `timestamp_sim`: 仿真时间戳（秒）
  - `joint_positions` / `joint_velocities`: 6-DoF 关节状态
  - `gripper_opening`: 夹爪开合度（`0.0 ~ 1.0`）
  - `eef_pose`: 末端执行器当前位姿（可选，模拟端侧 FK 或感知输入）
  - `rgb_frame` / `depth_frame` / `detected_objects`: 视觉传感器观测（含可配置的传感器噪声与感知延迟）
- **控制输出 (`ControlAction`)**：
  - 支持两种控制模式：`JOINT_POSITION`（目标关节角 + 夹爪指令）与 `EEF_POSE`（目标末端位姿 + 夹爪指令）
  - `client_timestamp_ns` 与 `seq_id`：用于测量端侧控制耗时与指令乱序/超时

#### 两种同步模式
1. **确定性锁步模式 (`LOCKSTEP`)**：
   - 仿真器以 `dt_sim`（如 `1/120 s`）推进物理步，每 `N` 步（如 `dt_ctrl = 1/20 s`，`N=6`）触发一次观测发布并等待算法返回一帧 `ControlAction`。
   - 优点：100% 可复现（Deterministic），适合回归测试与问题场景精确重放。
2. **异步实时/延迟仿真模式 (`ASYNC_REALTIME`)**：
   - 独立时钟驱动仿真与算法进程；当算法推理超时时，仿真端按零阶保持（ZOH）维持上一帧控制指令或触发安全超时告警。
   - 优点：可真实暴露端侧算法算力瓶颈、通信抖动与控制延迟带来的物理失稳。

---

## 3. AI + 物理混合评测指标体系

为避免“唯成功率论”和“纯大模型主观打分”，系统将评测拆分为两层硬软结合的指标：

### 3.1 Layer 1：确定性物理与控制指标 (`PhysicsMetrics`)

| 指标名称 | 物理定义与计算方式 | 关注工程问题 |
| :--- | :--- | :--- |
| `task_success` | 物体最终落入目标容差半径且保持稳定（非抛掷/弹飞） | 任务基础完成度 |
| `grasp_stability` | 抓取闭合后至放置前，物体相对末端滑移量及掉落次数 | 夹爪力控与抓取姿态 |
| `goal_position_error_m` | 结束时刻目标物中心与目标放置点的欧氏距离 | 定位与释放精度 |
| `trajectory_jerk_rms` | 末端加速度变化率 $\dddot{x}$ 的均方根 | 控制平滑性、机械冲击 |
| `path_efficiency` | 最优直线/参考轨迹长度与实际末端路径长度之比 | 规划绕行或无效震荡 |
| `collision_count` | 非目标接触（桌面强碰撞、障碍物碰撞、自碰撞）累计次数 | 安全性与避障能力 |
| `joint_limit_violations` | 关节角或关节速度超出 URDF 物理限位次数 | 运动学约束合规性 |
| `avg_control_latency_ms` | 算法响应耗时均值及超时率 | 端侧计算实时性 |

### 3.2 Layer 2：AI 语义与失败归因指标 (`AIEvaluator`)

AI 评测模块接收**关键帧视觉快照**（Start / Approach / Pre-Grasp / Grasp / Lift / Place / End）以及**物理轨迹摘要统计**，输出结构化 JSON 评估结果：

1. **分维度行为评分（0 ~ 100）**：
   - `instruction_alignment`：动作序列是否符合任务语义与阶段逻辑
   - `approach_strategy`：预抓取对齐（Top-down / 避障高度）是否合理
   - `motion_naturalness`：是否存在犹豫、往复抖动或异常姿态
   - `safety_awareness`：面对障碍物或限位时的安全裕度表现
2. **失败归因分类（Failure Taxonomy）**：
   - `SUCCESS`：完整成功
   - `PERCEPTION_OFFSET`：视觉感知偏差导致抓偏
   - `PREMATURE_GRASP`：未到位即闭合夹爪导致抓空
   - `COLLISION_APPROACH`：接近阶段碰撞桌面或障碍物
   - `SLIP_DROP`：抓起后滑落或移动途中掉落
   - `KINEMATIC_UNREACHABLE`：目标超出工作空间或奇异点失败
   - `TIMEOUT_OSCILLATION`：在目标附近震荡导致步数超时
3. **可解释改进建议（Actionable Feedback）**：生成面向算法工程师的自然语言诊断报告。

> **离线与在线双模式**：
> - **LLM / VLM API 模式**：支持通过 OpenAI-compatible / Gemini 接口调用真实多模态模型进行视觉+轨迹评估。
> - **确定性离线 Heuristic-AI 模式**：在无外部 API Key 或离线 CI 环境下，使用基于物理特征向量与时序状态规则的内置可解释诊断引擎，保证结构化输出 Schema 与评分逻辑完全一致。

---

## 4. 关键工程目录规划

```text
SimEval-Robo/
├── assets/
│   ├── urdf/                      # 6-DoF 机械臂 URDF 本体模型与夹爪定义
│   └── usd/                       # Isaac Sim USD 场景配置描述
├── configs/
│   └── scenarios/                 # Pick & Place 标准用例、干扰测试、域随机化 YAML
├── cpp_bridge/                    # C++17 非侵入式端侧算法接口与环形状态缓冲示例
├── docker/                        # Linux + NVIDIA Isaac Sim + ROS2 Humble 容器编排
├── docs/                          # 架构设计、接口规范、使用手册
├── ros2_ws/                       # ROS2 功能包（仿真 Bridge 节点与话题协议）
├── src/simeval_robo/
│   ├── core/                      # 统一数据结构、配置解析、时钟与类型契约
│   ├── backends/                  # SimBackend 抽象 + IsaacSimBackend + KinematicLocalBackend
│   ├── bridge/                    # 非侵入式通信桥 (ROS2 / TCP JSON-RPC / 延迟注入)
│   ├── recorder/                  # 确定性 Flight Recorder 与问题场景快照复现
│   ├── metrics/                   # Layer 1 物理指标 + Layer 2 AI 语义评测器 + 综合评分
│   ├── policies/                  # 示例解耦算法 (Baseline IK Policy & Flawed Policy)
│   └── runner/                    # 批量测试调度与 Markdown/JSON 报告生成
└── tests/                         # 单元测试与端到端闭环集成测试
```
