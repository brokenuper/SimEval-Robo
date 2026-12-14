"""核心数据契约定义：仿真后端、通信桥、策略算法与评测引擎共享的统一结构。"""

from dataclasses import asdict, dataclass, field
from enum import Enum


class ControlMode(str, Enum):
    """控制指令模式：关节空间位置控制或末端位姿控制。"""

    JOINT_POSITION = "joint_position"
    EEF_POSE = "eef_pose"


class SyncMode(str, Enum):
    """仿真与算法的同步模式：确定性锁步或异步实时。"""

    LOCKSTEP = "lockstep"
    ASYNC_REALTIME = "async_realtime"


class FailureCategory(str, Enum):
    """AI 语义评测输出的失败根因分类。"""

    SUCCESS = "SUCCESS"
    PERCEPTION_OFFSET = "PERCEPTION_OFFSET"
    PREMATURE_GRASP = "PREMATURE_GRASP"
    COLLISION_APPROACH = "COLLISION_APPROACH"
    SLIP_DROP = "SLIP_DROP"
    KINEMATIC_UNREACHABLE = "KINEMATIC_UNREACHABLE"
    TIMEOUT_OSCILLATION = "TIMEOUT_OSCILLATION"
    JOINT_LIMIT_FAULT = "JOINT_LIMIT_FAULT"


@dataclass
class ObstacleSpec:
    """桌面轴对齐长方体障碍物规格。"""

    name: str
    center: tuple
    size: tuple


@dataclass
class ScenarioConfig:
    """单个仿真评测场景的完整配置（支持域随机化与噪声/延迟注入）。"""

    name: str
    instruction: str
    seed: int = 42
    object_init_pos: tuple = (0.48, -0.18, 0.025)
    object_size: float = 0.05
    goal_pos: tuple = (0.48, 0.18, 0.025)
    goal_tolerance_m: float = 0.045
    obstacles: list = field(default_factory=list)
    perception_noise_std_m: float = 0.002
    action_delay_steps: int = 0
    pos_jitter_m: float = 0.0
    dt_sim: float = 1.0 / 60.0
    dt_ctrl: float = 0.05
    max_episode_steps: int = 240
    sync_mode: SyncMode = SyncMode.LOCKSTEP

    def to_dict(self):
        """序列化为可写入 JSON 的普通字典。"""
        data = asdict(self)
        data["sync_mode"] = self.sync_mode.value
        return data

    @classmethod
    def from_dict(cls, data):
        """从字典还原 ScenarioConfig，统一供 YAML 配置加载与轨迹回放复用。"""
        obstacles = []
        for item in data.get("obstacles", []):
            obstacles.append(
                ObstacleSpec(
                    name=item["name"],
                    center=tuple(item["center"]),
                    size=tuple(item["size"]),
                )
            )
        sync_val = data.get("sync_mode", SyncMode.LOCKSTEP.value)
        sync_mode = sync_val if isinstance(sync_val, SyncMode) else SyncMode(sync_val)
        return cls(
            name=data["name"],
            instruction=data.get("instruction", "Pick and place the target object."),
            seed=data.get("seed", 42),
            object_init_pos=tuple(data["object_init_pos"]),
            object_size=data.get("object_size", 0.05),
            goal_pos=tuple(data["goal_pos"]),
            goal_tolerance_m=data.get("goal_tolerance_m", 0.045),
            obstacles=obstacles,
            perception_noise_std_m=data.get("perception_noise_std_m", 0.002),
            action_delay_steps=data.get("action_delay_steps", 0),
            pos_jitter_m=data.get("pos_jitter_m", 0.0),
            dt_sim=data.get("dt_sim", 1.0 / 60.0),
            dt_ctrl=data.get("dt_ctrl", 0.05),
            max_episode_steps=data.get("max_episode_steps", 240),
            sync_mode=sync_mode,
        )


@dataclass
class AgentObservation:
    """暴露给外部算法（AUT）的非侵入式观测帧，不包含仿真器内部真值。"""

    seq_id: int
    sim_time_s: float
    joint_positions: list
    joint_velocities: list
    gripper_opening: float
    eef_pos: list
    eef_rpy: list
    detected_object_pos: list
    goal_pos: list
    obstacles: list = field(default_factory=list)
    instruction: str = ""
    rgb_summary: dict = None

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(
            seq_id=data["seq_id"],
            sim_time_s=data["sim_time_s"],
            joint_positions=list(data["joint_positions"]),
            joint_velocities=list(data["joint_velocities"]),
            gripper_opening=data["gripper_opening"],
            eef_pos=list(data["eef_pos"]),
            eef_rpy=list(data["eef_rpy"]),
            detected_object_pos=list(data["detected_object_pos"]),
            goal_pos=list(data["goal_pos"]),
            obstacles=list(data.get("obstacles", [])),
            instruction=data.get("instruction", ""),
            rgb_summary=data.get("rgb_summary"),
        )


@dataclass
class ControlAction:
    """外部算法返回的控制指令（支持关节角目标或末端位姿目标）。"""

    seq_id: int
    mode: ControlMode = ControlMode.EEF_POSE
    target_joints: list = None
    target_eef_pos: list = None
    target_eef_rpy: list = None
    gripper_target: float = 1.0  # 1.0 表示完全张开，0.0 表示完全闭合
    client_timestamp_ns: int = 0

    def to_dict(self):
        data = asdict(self)
        data["mode"] = self.mode.value
        return data

    @classmethod
    def from_dict(cls, data):
        mode_val = data.get("mode", ControlMode.EEF_POSE.value)
        mode = mode_val if isinstance(mode_val, ControlMode) else ControlMode(mode_val)
        return cls(
            seq_id=data["seq_id"],
            mode=mode,
            target_joints=data.get("target_joints"),
            target_eef_pos=data.get("target_eef_pos"),
            target_eef_rpy=data.get("target_eef_rpy"),
            gripper_target=data.get("gripper_target", 1.0),
            client_timestamp_ns=data.get("client_timestamp_ns", 0),
        )


@dataclass
class GroundTruthState:
    """仿真器内部物理真值（对被测算法不可见，仅供评测与回放使用）。"""

    sim_time_s: float
    joint_positions: list
    joint_velocities: list
    eef_pos: list
    eef_rpy: list
    gripper_opening: float
    object_pos: list
    goal_pos: list
    is_grasped: bool
    collision_events: list = field(default_factory=list)
    joint_limit_violated: bool = False
    ik_residual_m: float = 0.0
    slip_distance_m: float = 0.0


@dataclass
class StepRecord:
    """单步闭环交互记录（观测、动作、真值、控制耗时与可选物理快照）。"""

    step_idx: int
    observation: AgentObservation
    action: ControlAction
    ground_truth: GroundTruthState
    control_latency_ms: float
    snapshot: dict = None


@dataclass
class EpisodeTrajectory:
    """单次完整评测回合的轨迹与结束状态。"""

    scenario: ScenarioConfig
    backend_name: str
    policy_name: str
    records: list = field(default_factory=list)
    terminated_reason: str = "max_steps"
    task_success: bool = False


@dataclass
class PhysicsMetrics:
    """Layer 1 确定性物理与控制质量指标。"""

    task_success: bool
    goal_position_error_m: float
    grasp_achieved: bool
    grasp_drop_count: int
    grasp_stability_score: float
    trajectory_length_m: float
    optimal_path_length_m: float
    path_efficiency: float
    trajectory_jerk_rms: float
    collision_count: int
    joint_limit_violations: int
    avg_control_latency_ms: float
    p95_control_latency_ms: float
    steps_taken: int
    completion_time_s: float


@dataclass
class AIEvaluationResult:
    """Layer 2 AI 语义评分、失败归因与改进建议结果。"""

    evaluator_mode: str  # "llm_judge" 或 "heuristic_offline"
    overall_score: float
    instruction_alignment: float
    approach_strategy: float
    motion_naturalness: float
    safety_awareness: float
    failure_category: FailureCategory
    diagnosis_summary: str
    improvement_suggestions: list = field(default_factory=list)
    keyframe_notes: list = field(default_factory=list)


@dataclass
class EpisodeEvaluationReport:
    """单回合汇总评测报告（融合 Layer 1 物理指标与 Layer 2 AI 评测）。"""

    scenario_name: str
    seed: int
    policy_name: str
    backend_name: str
    physics: PhysicsMetrics
    ai_eval: AIEvaluationResult
    composite_score: float
