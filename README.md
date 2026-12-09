# SimEval-Robo

**以 AI 为基础的评测指标、支持非侵入式算法交互的具身智能体仿真评测系统**

面向机械臂操作（Pick & Place）场景设计，目标生产环境对齐 **Linux / Docker + NVIDIA Isaac Sim + ROS2** 工业生态，同时内置 **纯 Python 轻量级 6-DoF 运动学仿真后端与跨进程通信桥**，可在无 GPU 的本地环境中直接运行完整的算法交互闭环与 AI 混合评测流水线。

## 核心特性

1. **双引擎仿真架构（Isaac Sim + 本地兼容后端）**
   - `IsaacSimBackend`：面向 Linux + Docker + Isaac Sim（USD / URDF Articulation / RGB-D Camera）的标准实现。
   - `KinematicLocalBackend`：内置 6-DoF 机械臂正逆运动学解算（FK/DLS-IK）、夹爪物理接触与刚体抓取状态机，无需 GPU 即可 100% 跑通闭环控制、噪声注入与场景复现。
2. **非侵入式算法交互层（Non-Invasive Bridge）**
   - 算法侧完全与仿真后端解耦，支持 **ROS2 Topic/Clock 桥接** 与 **独立进程 TCP JSON-RPC 桥接**。
   - 支持 **Lock-step 确定性锁步** 与 **延迟/抖动注入**，并附带 `cpp_bridge` C++17 端侧状态接收参考实现。
3. **问题场景录制与一键复现（Flight Recorder）**
   - 全量记录每一步随机种子、物理状态快照、观测输入与算法输出，支持从任意失败帧回放复现。
4. **AI + 物理混合评测指标引擎**
   - **Layer 1（物理与控制）**：Task Success、Grasp Stability、Goal Error、Trajectory Jerk、Path Efficiency、Collision Count、Control Latency。
   - **Layer 2（AI 语义与归因）**：支持接入 VLM/LLM-as-a-Judge（OpenAI/Gemini 兼容协议）或离线启发式推理引擎，输出多维行为打分、失败归因分类（Failure Taxonomy）与改进建议。

## 快速开始

详细系统设计与模块划分请参阅 [ARCHITECTURE.md](docs/ARCHITECTURE.md)。
