"""NVIDIA Isaac Sim 4.5.0 生产级仿真后端：基于官方 9-DoF Franka Panda、PhysX 刚体接触与真实 RGB-D 相机。

提供与 KinematicLocalBackend 完全一致的 SimBackend 契约：
  - 支持 7 轴机械臂 Lula 逆运动学（居中 TCP 坐标系 right_gripper）与二指平行夹爪驱动；
  - 支持动态生成场景障碍物、随机种子域随机化、观测噪声与端侧控制延迟注入；
  - 支持真实俯视 RGB + Depth 帧采集、夹爪物理抓取/滑移与碰撞事件记录、全状态快照回放。
"""

from collections import deque
import copy
import os
import numpy as np

from simeval_robo.backends.base import SimBackend
from simeval_robo.core.types import (
    AgentObservation,
    ControlAction,
    ControlMode,
    GroundTruthState,
    ScenarioConfig,
)


# Franka 9-DoF 初始悬停姿态（7 臂关节 + 2 指关节完全张开 0.04m）
FRANKA_HOME_JOINTS = np.array(
    [0.0, -0.57, 0.0, -2.81, 0.0, 3.037, 0.785, 0.04, 0.04],
    dtype=float,
)


class IsaacSimUnavailableError(RuntimeError):
    """当前 Python 环境未安装 Isaac Sim 运行时抛出的异常。"""


def _point_in_aabb(point, center, size, margin=0.0):
    """判断三维点是否落入带安全裕度的轴对齐包围盒（AABB）内。"""
    half = np.asarray(size, dtype=float) * 0.5 + margin
    c = np.asarray(center, dtype=float)
    return bool(np.all(np.abs(point - c) <= half))


class IsaacSimBackend(SimBackend):
    """生产级 Isaac Sim（4.5+）Franka Panda + PhysX + RGB-D 仿真后端。"""

    name = "isaac_sim"

    def __init__(self, headless=True, enable_camera=True, camera_resolution=(640, 480)):
        self.headless = headless
        self.enable_camera = enable_camera
        self.camera_resolution = tuple(camera_resolution)

        self._sim_app = None
        self._world = None
        self._robot = None
        self._ik_solver = None
        self._target_cube = None
        self._camera = None
        self._high_friction_mat = None
        self._link_prims = []
        self._obstacle_names = []
        self._arm_lower = None
        self._arm_upper = None

        # 运行时缓存 Isaac Sim 工具类与转换函数，避免在高频 step 中重复 import
        self._euler_to_quat = None
        self._mat_to_euler = None
        self._articulation_action_cls = None
        self._fixed_cuboid_cls = None

        self._scenario = None
        self._rng = np.random.default_rng(42)
        self._seq_id = 0
        self._sim_time_s = 0.0
        self._action_queue = deque()
        self._is_grasped = False
        self._last_gripper_target = 1.0
        self._prev_tcp_obj_dist = None
        self._last_collision_events = []
        self._last_limit_violated = False
        self._last_ik_residual = 0.0
        self._last_slip_dist = 0.0
        self._latest_rgb = None
        self._latest_rgb_summary = None

        self._ensure_isaac_imported()

    def _ensure_isaac_imported(self):
        """校验当前解释器是否具备 Isaac Sim 运行时。"""
        try:
            from isaacsim import SimulationApp  # noqa: F401
        except ImportError:
            try:
                from omni.isaac.kit import SimulationApp  # noqa: F401
            except ImportError as exc:
                raise IsaacSimUnavailableError(
                    "未检测到 Isaac Sim 运行时，请在 Docker 容器（docker/docker-compose.yml）中运行，"
                    "或切换为 backend='kinematic_local'。"
                ) from exc

    def _init_stage(self):
        """懒加载初始化 SimulationApp、桌面场景、Franka Panda 与俯视 RGB-D 相机。"""
        if self._world is not None:
            return
        try:
            from isaacsim import SimulationApp
        except ImportError:
            from omni.isaac.kit import SimulationApp

        self._sim_app = SimulationApp({"headless": self.headless})

        from pxr import UsdLux
        from isaacsim.core.api import World
        from isaacsim.core.api.materials import PhysicsMaterial
        from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
        from isaacsim.core.prims import XFormPrim
        from isaacsim.core.utils.rotations import euler_angles_to_quat, matrix_to_euler_angles
        from isaacsim.core.utils.types import ArticulationAction
        from isaacsim.robot.manipulators.examples.franka import Franka, KinematicsSolver
        from isaacsim.sensors.camera import Camera

        self._euler_to_quat = euler_angles_to_quat
        self._mat_to_euler = matrix_to_euler_angles
        self._articulation_action_cls = ArticulationAction
        self._fixed_cuboid_cls = FixedCuboid

        self._world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 60.0, rendering_dt=1.0 / 20.0)
        self._world.scene.add_default_ground_plane()

        # 穹顶均匀照明，确保无头 RTX 相机渲染亮度清晰
        dome_light = UsdLux.DomeLight.Define(self._world.stage, "/World/DomeLight")
        dome_light.CreateIntensityAttr(1000.0)

        # 高摩擦零回弹材质，保证 Franka 二指夹爪抓取刚体方块时稳定不滑脱
        self._high_friction_mat = PhysicsMaterial(
            prim_path="/World/Materials/HighFriction",
            static_friction=1.5,
            dynamic_friction=1.2,
            restitution=0.0,
        )

        self._world.scene.add(
            FixedCuboid(
                prim_path="/World/Table",
                name="table",
                position=np.array([0.45, 0.0, -0.02], dtype=float),
                scale=np.array([0.9, 1.0, 0.04], dtype=float),
                color=np.array([0.55, 0.57, 0.60], dtype=float),
                physics_material=self._high_friction_mat,
            )
        )

        self._target_cube = self._world.scene.add(
            DynamicCuboid(
                prim_path="/World/TargetObject",
                name="target_cube",
                position=np.array([0.48, -0.18, 0.025], dtype=float),
                size=0.05,
                mass=0.08,
                color=np.array([0.85, 0.15, 0.15], dtype=float),
                physics_material=self._high_friction_mat,
            )
        )

        self._robot = self._world.scene.add(Franka(prim_path="/World/Franka", name="franka"))

        if self.enable_camera:
            # 俯视 RGB-D 相机：绕 Y 轴俯仰 +90 度垂直朝下（-Z）覆盖整个工作桌面
            self._camera = Camera(
                prim_path="/World/OverheadCamera",
                position=np.array([0.42, 0.0, 1.30], dtype=float),
                frequency=20,
                resolution=self.camera_resolution,
                orientation=euler_angles_to_quat(np.array([0.0, 90.0, 0.0]), degrees=True),
            )

        self._world.reset()

        # KinematicsSolver 默认以 right_gripper（两指垫几何中心）作为末端 TCP 坐标系
        self._ik_solver = KinematicsSolver(self._robot)
        self._arm_lower = np.asarray(self._robot.dof_properties["lower"][:7], dtype=float)
        self._arm_upper = np.asarray(self._robot.dof_properties["upper"][:7], dtype=float)

        # 缓存手臂关键连杆句柄，用于障碍物碰撞语义判定
        self._link_prims = []
        for path in ("/World/Franka/panda_hand", "/World/Franka/panda_link4", "/World/Franka/panda_link6"):
            if self._world.stage.GetPrimAtPath(path).IsValid():
                self._link_prims.append(XFormPrim(path))

        if self.enable_camera and self._camera is not None:
            self._camera.initialize()
            self._camera.add_distance_to_image_plane_to_frame()

    def _sync_obstacles(self, obstacles):
        """清理上一回合的障碍物并按当前 ScenarioConfig 动态生成 PhysX 静态障碍物。"""
        for name in self._obstacle_names:
            if self._world.scene.object_exists(name):
                self._world.scene.remove_object(name)
        self._obstacle_names = []

        for idx, obs in enumerate(obstacles):
            obs_name = f"scenario_obs_{idx}"
            prim_path = f"/World/Obstacles/obs_{idx}"
            self._world.scene.add(
                self._fixed_cuboid_cls(
                    prim_path=prim_path,
                    name=obs_name,
                    position=np.asarray(obs.center, dtype=float),
                    size=1.0,
                    scale=np.asarray(obs.size, dtype=float),
                    color=np.array([0.30, 0.35, 0.42], dtype=float),
                )
            )
            self._obstacle_names.append(obs_name)

    def _capture_camera(self):
        """从俯视相机读取最新 RGB 与深度图，更新缓存图像与观测摘要统计。"""
        if not self.enable_camera or self._camera is None:
            self._latest_rgb = None
            self._latest_rgb_summary = None
            return

        rgba = self._camera.get_rgba()
        summary = {
            "camera_id": "OverheadCamera",
            "resolution": [int(self.camera_resolution[0]), int(self.camera_resolution[1])],
        }

        if rgba is not None and rgba.size > 0:
            rgb_arr = rgba[..., :3]
            if np.issubdtype(rgb_arr.dtype, np.floating) and float(np.max(rgb_arr)) <= 1.0:
                rgb_u8 = np.clip(rgb_arr * 255.0, 0.0, 255.0).astype(np.uint8)
            else:
                rgb_u8 = np.clip(rgb_arr, 0, 255).astype(np.uint8)
            self._latest_rgb = rgb_u8
            summary["rgb_mean"] = round(float(rgb_u8.mean()), 2)
            summary["rgb_std"] = round(float(rgb_u8.std()), 2)

        depth = self._camera.get_depth()
        if depth is not None and depth.size > 0:
            finite_mask = np.isfinite(depth)
            if np.any(finite_mask):
                valid_depth = depth[finite_mask]
                cy, cx = depth.shape[0] // 2, depth.shape[1] // 2
                summary["depth_min_m"] = round(float(np.min(valid_depth)), 4)
                if np.isfinite(depth[cy, cx]):
                    summary["depth_center_m"] = round(float(depth[cy, cx]), 4)

        self._latest_rgb_summary = summary

    def _compute_tcp_pose(self):
        """读取居中 TCP（right_gripper）的世界位置与外旋 XYZ 欧拉角。"""
        eef_pos, eef_rot = self._ik_solver.compute_end_effector_pose()
        eef_pos = np.asarray(eef_pos, dtype=float)
        eef_rpy = self._mat_to_euler(np.asarray(eef_rot, dtype=float)).tolist()
        return eef_pos, eef_rpy

    def _check_collisions(self, tcp_pos, obj_pos):
        """检测末端触桌以及 TCP、关键连杆、已抓取物体与动态障碍物的碰撞。"""
        events = []
        if float(tcp_pos[2]) < 0.006:
            events.append("eef_table_collision")

        if not self._scenario.obstacles:
            return events

        link_positions = []
        for xp in self._link_prims:
            pos_arr, _ = xp.get_world_poses()
            link_positions.append(np.asarray(pos_arr[0], dtype=float))

        for obs in self._scenario.obstacles:
            if _point_in_aabb(tcp_pos, obs.center, obs.size, margin=0.02):
                events.append(f"eef_obstacle_{obs.name}")
            for lp in link_positions:
                if _point_in_aabb(lp, obs.center, obs.size, margin=0.025):
                    events.append(f"arm_obstacle_{obs.name}")
                    break
            if self._is_grasped and _point_in_aabb(
                obj_pos, obs.center, obs.size, margin=self._scenario.object_size * 0.5
            ):
                events.append(f"object_obstacle_{obs.name}")

        return events

    def reset(self, scenario):
        """按 ScenarioConfig 重置物理世界、障碍物、机械臂姿态、目标物随机扰动与延迟队列。"""
        self._init_stage()
        self._scenario = scenario
        self._rng = np.random.default_rng(scenario.seed)
        self._seq_id = 0
        self._sim_time_s = 0.0
        self._is_grasped = False
        self._last_gripper_target = 1.0
        self._prev_tcp_obj_dist = None
        self._last_collision_events = []
        self._last_limit_violated = False
        self._last_ik_residual = 0.0
        self._last_slip_dist = 0.0

        self._sync_obstacles(scenario.obstacles)
        self._world.reset()

        # 显式将 Franka 关节置为张开夹爪的初始悬停姿态（避免 USD 默认半闭夹爪）
        self._robot.set_joint_positions(FRANKA_HOME_JOINTS)
        self._robot.set_joint_velocities(np.zeros(9, dtype=float))

        # 施加 XY 平面域随机化初始位置抖动，保持物体贴合桌面
        jitter = np.zeros(3, dtype=float)
        if scenario.pos_jitter_m > 0.0:
            jitter[:2] = self._rng.uniform(-scenario.pos_jitter_m, scenario.pos_jitter_m, size=2)
        init_obj_pos = np.asarray(scenario.object_init_pos, dtype=float) + jitter
        init_obj_pos[2] = max(float(init_obj_pos[2]), scenario.object_size * 0.5)

        self._target_cube.set_world_pose(
            position=init_obj_pos,
            orientation=np.array([1.0, 0.0, 0.0, 0.0], dtype=float),
        )
        self._target_cube.set_linear_velocity(np.zeros(3, dtype=float))
        self._target_cube.set_angular_velocity(np.zeros(3, dtype=float))

        # 初始化控制延迟缓冲队列
        self._action_queue.clear()
        for _ in range(max(0, scenario.action_delay_steps)):
            self._action_queue.append(
                ControlAction(
                    seq_id=0,
                    mode=ControlMode.JOINT_POSITION,
                    target_joints=FRANKA_HOME_JOINTS[:7].tolist(),
                    gripper_target=1.0,
                )
            )

        # 预热 8 个物理子步，让物体与机械臂稳定并刷新相机首帧
        warmup_steps = 8
        for i in range(warmup_steps):
            self._robot.apply_action(self._articulation_action_cls(joint_positions=FRANKA_HOME_JOINTS))
            self._world.step(render=(self.enable_camera and i == warmup_steps - 1))

        self._capture_camera()
        return self.get_observation()

    def step(self, action):
        """将控制指令映射为 9-DoF 关节目标并推进一个控制周期的 PhysX 物理子步。"""
        if self._scenario is None or self._world is None:
            raise RuntimeError("调用 step() 前必须先调用 reset()")

        # 控制延迟队列：先进先出取出本步生效指令
        self._action_queue.append(action)
        effective_action = self._action_queue.popleft()

        q_cur = np.asarray(self._robot.get_joint_positions(), dtype=float)
        limit_violated = False
        target_eef_pos = None

        if effective_action.mode == ControlMode.JOINT_POSITION and effective_action.target_joints is not None:
            raw_arm = np.asarray(effective_action.target_joints[:7], dtype=float)
            q_arm_target = np.clip(raw_arm, self._arm_lower, self._arm_upper)
            limit_violated = bool(np.any(np.abs(raw_arm - q_arm_target) > 1e-5))
        elif effective_action.target_eef_pos is not None:
            target_eef_pos = np.asarray(effective_action.target_eef_pos, dtype=float)
            rpy = effective_action.target_eef_rpy if effective_action.target_eef_rpy is not None else [0.0, float(np.pi), 0.0]
            target_quat = self._euler_to_quat(np.asarray(rpy, dtype=float))
            ik_act, ok = self._ik_solver.compute_inverse_kinematics(target_eef_pos, target_quat)
            if ok and ik_act is not None and ik_act.joint_positions is not None:
                raw_arm = np.asarray(ik_act.joint_positions[:7], dtype=float)
                q_arm_target = np.clip(raw_arm, self._arm_lower, self._arm_upper)
                limit_violated = bool(np.any(np.abs(raw_arm - q_arm_target) > 1e-5))
            else:
                q_arm_target = q_cur[:7].copy()
        else:
            q_arm_target = q_cur[:7].copy()

        # 映射归一化夹爪指令 [0, 1] 到单指行程 [0, 0.04m]
        self._last_gripper_target = float(np.clip(effective_action.gripper_target, 0.0, 1.0))
        finger_q = 0.04 * self._last_gripper_target
        full_q = np.concatenate([q_arm_target, [finger_q, finger_q]])

        substeps = max(1, int(round(self._scenario.dt_ctrl / self._scenario.dt_sim)))
        dt_sub = self._scenario.dt_ctrl / substeps
        collisions = []
        slip_dist = 0.0

        for sub_idx in range(substeps):
            self._robot.apply_action(self._articulation_action_cls(joint_positions=full_q))
            # 仅在每个控制周期的最后一个物理子步执行 RTX 渲染（20Hz），兼顾画质与吞吐
            need_render = self.enable_camera and (sub_idx == substeps - 1)
            self._world.step(render=need_render)
            self._sim_time_s += dt_sub

            q_now = np.asarray(self._robot.get_joint_positions(), dtype=float)
            tcp_pos, _ = self._compute_tcp_pose()
            obj_pos, _ = self._target_cube.get_world_pose()
            obj_pos = np.asarray(obj_pos, dtype=float)

            # 物理抓取判定：夹爪处于闭合指令、指距卡住物体宽度且 TCP 紧邻物体中心
            finger_gap = float(q_now[7] + q_now[8])
            dist_tcp_obj = float(np.linalg.norm(tcp_pos - obj_pos))
            was_grasped = self._is_grasped
            self._is_grasped = (
                self._last_gripper_target < 0.5
                and (0.008 < finger_gap < self._scenario.object_size + 0.012)
                and (dist_tcp_obj < self._scenario.object_size * 0.5 + 0.038)
            )

            # 统计抓持期间物体相对 TCP 的动态滑移量
            if was_grasped and self._is_grasped and self._prev_tcp_obj_dist is not None:
                delta_slip = abs(dist_tcp_obj - self._prev_tcp_obj_dist)
                if delta_slip > 0.0015:
                    slip_dist += delta_slip
            self._prev_tcp_obj_dist = dist_tcp_obj if self._is_grasped else None

            collisions.extend(self._check_collisions(tcp_pos, obj_pos))

        tcp_final, _ = self._compute_tcp_pose()
        ik_residual = 0.0
        if target_eef_pos is not None:
            ik_residual = float(np.linalg.norm(tcp_final - target_eef_pos))

        self._seq_id += 1
        self._last_collision_events = sorted(set(collisions))
        self._last_limit_violated = limit_violated
        self._last_ik_residual = ik_residual
        self._last_slip_dist = slip_dist

        self._capture_camera()
        return self.get_observation()

    def get_observation(self):
        """生成带可配置感知噪声与真实相机统计摘要的观测帧。"""
        if self._scenario is None or self._robot is None:
            raise RuntimeError("IsaacSimBackend 尚未初始化，请先调用 reset()")

        q = np.asarray(self._robot.get_joint_positions(), dtype=float)
        qd = np.asarray(self._robot.get_joint_velocities(), dtype=float)
        eef_pos, eef_rpy = self._compute_tcp_pose()
        gripper_opening = float(np.clip((q[7] + q[8]) / 0.08, 0.0, 1.0))

        obj_pos, _ = self._target_cube.get_world_pose()
        noise = self._rng.normal(0.0, self._scenario.perception_noise_std_m, size=3)
        detected_obj = (np.asarray(obj_pos, dtype=float) + noise).tolist()
        detected_obj[2] = max(0.005, detected_obj[2])

        obstacles_obs = []
        for obs in self._scenario.obstacles:
            obstacles_obs.append({"name": obs.name, "center": list(obs.center), "size": list(obs.size)})

        return AgentObservation(
            seq_id=self._seq_id,
            sim_time_s=round(self._sim_time_s, 6),
            joint_positions=q[:7].tolist(),
            joint_velocities=qd[:7].tolist(),
            gripper_opening=gripper_opening,
            eef_pos=eef_pos.tolist(),
            eef_rpy=eef_rpy,
            detected_object_pos=detected_obj,
            goal_pos=list(self._scenario.goal_pos),
            obstacles=obstacles_obs,
            instruction=self._scenario.instruction,
            rgb_summary=self._latest_rgb_summary,
        )

    def get_ground_truth(self):
        """返回无噪声物理真值（真实居中 TCP 位姿、抓取、碰撞、限位与滑移量）。"""
        q = np.asarray(self._robot.get_joint_positions(), dtype=float)
        qd = np.asarray(self._robot.get_joint_velocities(), dtype=float)
        eef_pos, eef_rpy = self._compute_tcp_pose()
        gripper_opening = float(np.clip((q[7] + q[8]) / 0.08, 0.0, 1.0))
        obj_pos, _ = self._target_cube.get_world_pose()

        return GroundTruthState(
            sim_time_s=round(self._sim_time_s, 6),
            joint_positions=q[:7].tolist(),
            joint_velocities=qd[:7].tolist(),
            eef_pos=eef_pos.tolist(),
            eef_rpy=eef_rpy,
            gripper_opening=gripper_opening,
            object_pos=np.asarray(obj_pos, dtype=float).tolist(),
            goal_pos=list(self._scenario.goal_pos),
            is_grasped=self._is_grasped,
            collision_events=list(self._last_collision_events),
            joint_limit_violated=self._last_limit_violated,
            ik_residual_m=self._last_ik_residual,
            slip_distance_m=self._last_slip_dist,
        )

    def get_latest_rgb(self):
        """返回最近一次渲染的俯视 RGB 图像数组（uint8, HxWx3）；未启用相机时返回 None。"""
        if self._latest_rgb is None:
            return None
        return self._latest_rgb.copy()

    def save_rgb_frame(self, output_path):
        """将最近一次渲染的 RGB 关键帧保存为 PNG 图片，供视觉检查与 VLM 评审使用。"""
        if self._latest_rgb is None:
            return None
        from PIL import Image

        parent_dir = os.path.dirname(output_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        Image.fromarray(self._latest_rgb).save(output_path)
        os.chmod(output_path, 0o644)
        return output_path

    def export_snapshot(self):
        """导出完整 PhysX 与随机数状态快照（含刚体线/角速度与延迟队列）。"""
        obj_pos, obj_quat = self._target_cube.get_world_pose()
        obj_lin_vel = self._target_cube.get_linear_velocity()
        obj_ang_vel = self._target_cube.get_angular_velocity()
        return {
            "backend": self.name,
            "scenario": self._scenario.to_dict(),
            "rng_state": copy.deepcopy(self._rng.bit_generator.state),
            "seq_id": self._seq_id,
            "sim_time_s": self._sim_time_s,
            "joint_positions": np.asarray(self._robot.get_joint_positions(), dtype=float).tolist(),
            "joint_velocities": np.asarray(self._robot.get_joint_velocities(), dtype=float).tolist(),
            "object_pos": np.asarray(obj_pos, dtype=float).tolist(),
            "object_quat": np.asarray(obj_quat, dtype=float).tolist(),
            "object_lin_vel": np.asarray(obj_lin_vel, dtype=float).tolist(),
            "object_ang_vel": np.asarray(obj_ang_vel, dtype=float).tolist(),
            "is_grasped": self._is_grasped,
            "last_gripper_target": self._last_gripper_target,
            "action_queue": [a.to_dict() for a in self._action_queue],
        }

    def restore_snapshot(self, snapshot):
        """从快照恢复 Franka 关节、刚体位姿速度、随机数生成器与控制延迟队列。"""
        self._init_stage()
        raw_sc = snapshot["scenario"]
        self._scenario = raw_sc if isinstance(raw_sc, ScenarioConfig) else ScenarioConfig.from_dict(raw_sc)
        self._rng = np.random.default_rng()
        self._rng.bit_generator.state = copy.deepcopy(snapshot["rng_state"])
        self._seq_id = int(snapshot["seq_id"])
        self._sim_time_s = float(snapshot["sim_time_s"])
        self._is_grasped = bool(snapshot.get("is_grasped", False))
        self._last_gripper_target = float(snapshot.get("last_gripper_target", 1.0))
        self._prev_tcp_obj_dist = None
        self._action_queue = deque(ControlAction.from_dict(a) for a in snapshot.get("action_queue", []))
        self._last_collision_events = []
        self._last_limit_violated = False
        self._last_ik_residual = 0.0
        self._last_slip_dist = 0.0

        self._robot.set_joint_positions(np.asarray(snapshot["joint_positions"], dtype=float))
        self._robot.set_joint_velocities(np.asarray(snapshot["joint_velocities"], dtype=float))
        self._target_cube.set_world_pose(
            position=np.asarray(snapshot["object_pos"], dtype=float),
            orientation=np.asarray(snapshot["object_quat"], dtype=float),
        )
        self._target_cube.set_linear_velocity(np.asarray(snapshot["object_lin_vel"], dtype=float))
        self._target_cube.set_angular_velocity(np.asarray(snapshot["object_ang_vel"], dtype=float))
        return self.get_observation()

    def close(self):
        """关闭 SimulationApp 释放 GPU 与 PhysX 资源。"""
        if self._sim_app is not None:
            self._sim_app.close()
            self._sim_app = None
            self._world = None
