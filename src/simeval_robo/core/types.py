"""Core data contracts shared across simulation backends, bridges, policies, and evaluators."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class ControlMode(str, Enum):
    JOINT_POSITION = "joint_position"
    EEF_POSE = "eef_pose"


class SyncMode(str, Enum):
    LOCKSTEP = "lockstep"
    ASYNC_REALTIME = "async_realtime"


class FailureCategory(str, Enum):
    SUCCESS = "SUCCESS"
    PERCEPTION_OFFSET = "PERCEPTION_OFFSET"
    PREMATURE_GRASP = "PREMATURE_GRASP"
    COLLISION_APPROACH = "COLLISION_APPROACH"
    SLIP_DROP = "SLIP_DROP"
    KINEMATIC_UNREACHABLE = "KINEMATIC_UNREACHABLE"
    TIMEOUT_OSCILLATION = "TIMEOUT_OSCILLATION"
    JOINT_LIMIT_FAULT = "JOINT_LIMIT_FAULT"


@dataclass(frozen=True)
class ObstacleSpec:
    name: str
    center: Tuple[float, float, float]
    size: Tuple[float, float, float]


@dataclass
class ScenarioConfig:
    name: str
    instruction: str
    seed: int = 42
    object_init_pos: Tuple[float, float, float] = (0.48, -0.18, 0.025)
    object_size: float = 0.05
    goal_pos: Tuple[float, float, float] = (0.48, 0.18, 0.025)
    goal_tolerance_m: float = 0.045
    obstacles: List[ObstacleSpec] = field(default_factory=list)
    perception_noise_std_m: float = 0.002
    action_delay_steps: int = 0
    pos_jitter_m: float = 0.0
    dt_sim: float = 1.0 / 60.0
    dt_ctrl: float = 0.05
    max_episode_steps: int = 240
    sync_mode: SyncMode = SyncMode.LOCKSTEP


@dataclass
class AgentObservation:
    """Non-invasive observation contract delivered to external algorithms."""

    seq_id: int
    sim_time_s: float
    joint_positions: List[float]
    joint_velocities: List[float]
    gripper_opening: float
    eef_pos: List[float]
    eef_rpy: List[float]
    detected_object_pos: List[float]
    goal_pos: List[float]
    obstacles: List[Dict[str, Any]] = field(default_factory=list)
    instruction: str = ""
    rgb_summary: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seq_id": self.seq_id,
            "sim_time_s": self.sim_time_s,
            "joint_positions": list(self.joint_positions),
            "joint_velocities": list(self.joint_velocities),
            "gripper_opening": self.gripper_opening,
            "eef_pos": list(self.eef_pos),
            "eef_rpy": list(self.eef_rpy),
            "detected_object_pos": list(self.detected_object_pos),
            "goal_pos": list(self.goal_pos),
            "obstacles": list(self.obstacles),
            "instruction": self.instruction,
            "rgb_summary": self.rgb_summary,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentObservation":
        return cls(
            seq_id=int(data["seq_id"]),
            sim_time_s=float(data["sim_time_s"]),
            joint_positions=[float(x) for x in data["joint_positions"]],
            joint_velocities=[float(x) for x in data["joint_velocities"]],
            gripper_opening=float(data["gripper_opening"]),
            eef_pos=[float(x) for x in data["eef_pos"]],
            eef_rpy=[float(x) for x in data["eef_rpy"]],
            detected_object_pos=[float(x) for x in data["detected_object_pos"]],
            goal_pos=[float(x) for x in data["goal_pos"]],
            obstacles=list(data.get("obstacles", [])),
            instruction=str(data.get("instruction", "")),
            rgb_summary=data.get("rgb_summary"),
        )


@dataclass
class ControlAction:
    """Command emitted by the Algorithm Under Test (AUT)."""

    seq_id: int
    mode: ControlMode = ControlMode.EEF_POSE
    target_joints: Optional[List[float]] = None
    target_eef_pos: Optional[List[float]] = None
    target_eef_rpy: Optional[List[float]] = None
    gripper_target: float = 1.0  # 1.0 = open, 0.0 = closed
    client_timestamp_ns: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seq_id": self.seq_id,
            "mode": self.mode.value,
            "target_joints": list(self.target_joints) if self.target_joints is not None else None,
            "target_eef_pos": list(self.target_eef_pos) if self.target_eef_pos is not None else None,
            "target_eef_rpy": list(self.target_eef_rpy) if self.target_eef_rpy is not None else None,
            "gripper_target": float(self.gripper_target),
            "client_timestamp_ns": int(self.client_timestamp_ns),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ControlAction":
        return cls(
            seq_id=int(data["seq_id"]),
            mode=ControlMode(data.get("mode", ControlMode.EEF_POSE.value)),
            target_joints=[float(x) for x in data["target_joints"]] if data.get("target_joints") is not None else None,
            target_eef_pos=[float(x) for x in data["target_eef_pos"]] if data.get("target_eef_pos") is not None else None,
            target_eef_rpy=[float(x) for x in data["target_eef_rpy"]] if data.get("target_eef_rpy") is not None else None,
            gripper_target=float(data.get("gripper_target", 1.0)),
            client_timestamp_ns=int(data.get("client_timestamp_ns", 0)),
        )


@dataclass
class GroundTruthState:
    """Simulator ground-truth state hidden from the algorithm, visible to evaluators and replay."""

    sim_time_s: float
    joint_positions: List[float]
    joint_velocities: List[float]
    eef_pos: List[float]
    eef_rpy: List[float]
    gripper_opening: float
    object_pos: List[float]
    goal_pos: List[float]
    is_grasped: bool
    collision_events: List[str] = field(default_factory=list)
    joint_limit_violated: bool = False
    ik_residual_m: float = 0.0
    slip_distance_m: float = 0.0


@dataclass
class StepRecord:
    step_idx: int
    observation: AgentObservation
    action: ControlAction
    ground_truth: GroundTruthState
    control_latency_ms: float
    snapshot: Optional[Dict[str, Any]] = None


@dataclass
class EpisodeTrajectory:
    scenario: ScenarioConfig
    backend_name: str
    policy_name: str
    records: List[StepRecord] = field(default_factory=list)
    terminated_reason: str = "max_steps"
    task_success: bool = False


@dataclass
class PhysicsMetrics:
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
    evaluator_mode: str  # "llm_judge" or "heuristic_offline"
    overall_score: float
    instruction_alignment: float
    approach_strategy: float
    motion_naturalness: float
    safety_awareness: float
    failure_category: FailureCategory
    diagnosis_summary: str
    improvement_suggestions: List[str] = field(default_factory=list)
    keyframe_notes: List[str] = field(default_factory=list)


@dataclass
class EpisodeEvaluationReport:
    scenario_name: str
    seed: int
    policy_name: str
    backend_name: str
    physics: PhysicsMetrics
    ai_eval: AIEvaluationResult
    composite_score: float
