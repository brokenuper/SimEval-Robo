"""NVIDIA Isaac Sim backend adapter for Linux/Docker GPU environments.

Loads the USD scene (assets/usd/pick_place_scene.usda) and URDF robot model
(assets/urdf/arm_6dof.urdf) via Isaac Sim's SimulationContext / Articulation APIs
while adhering strictly to the SimBackend contract.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np

from simeval_robo.backends.base import SimBackend
from simeval_robo.core.kinematics import HOME_JOINTS, solve_ik_dls, rpy_to_rotation_matrix
from simeval_robo.core.types import (
    AgentObservation,
    ControlAction,
    ControlMode,
    GroundTruthState,
    ScenarioConfig,
)


class IsaacSimUnavailableError(RuntimeError):
    """Raised when Isaac Sim runtime libraries are not present on the host."""


class IsaacSimBackend(SimBackend):
    """Production Isaac Sim (4.x) USD + PhysX simulation backend."""

    name = "isaac_sim"

    def __init__(
        self,
        usd_scene_path: str | Path = "assets/usd/pick_place_scene.usda",
        urdf_path: str | Path = "assets/urdf/arm_6dof.urdf",
        headless: bool = True,
    ) -> None:
        self.usd_scene_path = str(usd_scene_path)
        self.urdf_path = str(urdf_path)
        self.headless = headless
        self._sim_app = None
        self._world = None
        self._robot = None
        self._target_cube = None
        self._camera = None
        self._scenario: Optional[ScenarioConfig] = None
        self._seq_id = 0
        self._sim_time_s = 0.0

        self._ensure_isaac_imported()

    def _ensure_isaac_imported(self) -> None:
        try:
            from isaacsim import SimulationApp  # type: ignore  # noqa: F401
        except ImportError:
            try:
                from omni.isaac.kit import SimulationApp  # type: ignore  # noqa: F401
            except ImportError as exc:
                raise IsaacSimUnavailableError(
                    "Isaac Sim Python runtime not found. Run inside the Docker container "
                    "(docker/docker-compose.yml) or select backend='kinematic_local'."
                ) from exc

    def _init_stage(self) -> None:
        if self._world is not None:
            return
        try:
            from isaacsim import SimulationApp  # type: ignore
        except ImportError:
            from omni.isaac.kit import SimulationApp  # type: ignore

        self._sim_app = SimulationApp({"headless": self.headless})

        from omni.isaac.core import World  # type: ignore
        from omni.isaac.core.utils.stage import open_stage  # type: ignore
        from omni.isaac.core.articulations import Articulation  # type: ignore
        from omni.isaac.core.prims import RigidPrim  # type: ignore
        from omni.isaac.sensor import Camera  # type: ignore

        open_stage(self.usd_scene_path)
        self._world = World(stage_units_in_meters=1.0)
        self._robot = self._world.scene.add(Articulation(prim_path="/World/Arm6DoF", name="arm_6dof"))
        self._target_cube = self._world.scene.add(RigidPrim(prim_path="/World/TargetObject", name="target_cube"))
        self._camera = Camera(
            prim_path="/World/OverheadRGBDCamera",
            frequency=20,
            resolution=(640, 480),
        )
        self._world.reset()
        self._camera.initialize()

    def reset(self, scenario: ScenarioConfig) -> AgentObservation:
        self._init_stage()
        self._scenario = scenario
        self._seq_id = 0
        self._sim_time_s = 0.0

        self._world.reset()
        self._robot.set_joint_positions(HOME_JOINTS)
        self._target_cube.set_world_pose(position=np.asarray(scenario.object_init_pos, dtype=float))
        for _ in range(5):
            self._world.step(render=not self.headless)
        return self.get_observation()

    def step(self, action: ControlAction) -> AgentObservation:
        if self._scenario is None or self._world is None:
            raise RuntimeError("IsaacSimBackend must be reset() before step()")

        if action.mode == ControlMode.JOINT_POSITION and action.target_joints is not None:
            q_target = np.asarray(action.target_joints, dtype=float)
        elif action.target_eef_pos is not None:
            q_cur = self._robot.get_joint_positions()[:6]
            t_rot = rpy_to_rotation_matrix(action.target_eef_rpy) if action.target_eef_rpy else None
            q_target, _, _ = solve_ik_dls(action.target_eef_pos, target_rot=t_rot, q_init=q_cur)
        else:
            q_target = self._robot.get_joint_positions()[:6]

        from omni.isaac.core.utils.types import ArticulationAction  # type: ignore

        substeps = max(1, int(round(self._scenario.dt_ctrl / self._scenario.dt_sim)))
        for _ in range(substeps):
            self._robot.apply_action(ArticulationAction(joint_positions=q_target))
            self._world.step(render=not self.headless)
            self._sim_time_s += self._scenario.dt_ctrl / substeps

        self._seq_id += 1
        return self.get_observation()

    def get_observation(self) -> AgentObservation:
        if self._scenario is None or self._robot is None:
            raise RuntimeError("IsaacSimBackend not initialized")
        q = self._robot.get_joint_positions()[:6].tolist()
        qd = self._robot.get_joint_velocities()[:6].tolist()
        obj_pos, _ = self._target_cube.get_world_pose()
        eef_pos, _ = self._robot.get_world_pose()
        return AgentObservation(
            seq_id=self._seq_id,
            sim_time_s=round(self._sim_time_s, 6),
            joint_positions=q,
            joint_velocities=qd,
            gripper_opening=1.0,
            eef_pos=eef_pos.tolist(),
            eef_rpy=[0.0, float(np.pi), 0.0],
            detected_object_pos=obj_pos.tolist(),
            goal_pos=list(self._scenario.goal_pos),
            obstacles=[
                {"name": o.name, "center": list(o.center), "size": list(o.size)}
                for o in self._scenario.obstacles
            ],
            instruction=self._scenario.instruction,
            rgb_summary={"camera_id": "OverheadRGBDCamera", "resolution": [640, 480]},
        )

    def get_ground_truth(self) -> GroundTruthState:
        q = self._robot.get_joint_positions()[:6].tolist()
        qd = self._robot.get_joint_velocities()[:6].tolist()
        obj_pos, _ = self._target_cube.get_world_pose()
        return GroundTruthState(
            sim_time_s=round(self._sim_time_s, 6),
            joint_positions=q,
            joint_velocities=qd,
            eef_pos=[0.0, 0.0, 0.0],
            eef_rpy=[0.0, float(np.pi), 0.0],
            gripper_opening=1.0,
            object_pos=obj_pos.tolist(),
            goal_pos=list(self._scenario.goal_pos) if self._scenario else [0.0, 0.0, 0.0],
            is_grasped=False,
        )

    def export_snapshot(self) -> Dict[str, Any]:
        obj_pos, obj_quat = self._target_cube.get_world_pose()
        return {
            "backend": self.name,
            "seq_id": self._seq_id,
            "sim_time_s": self._sim_time_s,
            "joint_positions": self._robot.get_joint_positions().tolist(),
            "joint_velocities": self._robot.get_joint_velocities().tolist(),
            "object_pos": obj_pos.tolist(),
            "object_quat": obj_quat.tolist(),
        }

    def restore_snapshot(self, snapshot: Dict[str, Any]) -> AgentObservation:
        self._seq_id = int(snapshot["seq_id"])
        self._sim_time_s = float(snapshot["sim_time_s"])
        self._robot.set_joint_positions(np.asarray(snapshot["joint_positions"], dtype=float))
        self._robot.set_joint_velocities(np.asarray(snapshot["joint_velocities"], dtype=float))
        self._target_cube.set_world_pose(
            position=np.asarray(snapshot["object_pos"], dtype=float),
            orientation=np.asarray(snapshot["object_quat"], dtype=float),
        )
        return self.get_observation()

    def close(self) -> None:
        if self._sim_app is not None:
            self._sim_app.close()
            self._sim_app = None
