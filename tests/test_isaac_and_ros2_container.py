"""Isaac Sim 4.5.0（Franka Panda）与 ROS2 跨进程通信桥容器集成测试。

无 rclpy 或无 Isaac Sim 的宿主机环境会自动 skip；在 sim-eval 容器内运行时执行全链路验证。
"""

import subprocess
import sys
import numpy as np
import pytest

from simeval_robo.backends.kinematic_local import KinematicLocalBackend
from simeval_robo.bridge.ros2_bridge import ROS2NonInvasiveBridge
from simeval_robo.core.types import ControlAction, ControlMode, ObstacleSpec, ScenarioConfig
from simeval_robo.policies import BaselineIKPickPlacePolicy


def _has_module(mod_name):
    try:
        __import__(mod_name)
        return True
    except ImportError:
        return False


def test_ros2_bridge_closed_loop_with_external_cli_agent():
    """验证 ROS2NonInvasiveBridge 与独立子进程 cli_agent 通过 ROS2 话题完成抓取闭环。"""
    if not _has_module("rclpy"):
        pytest.skip("当前环境未安装 rclpy，跳过 ROS2 集成测试")

    scenario = ScenarioConfig(
        name="ros2_subprocess_pick_place",
        instruction="Pick up the cube and place it on the goal zone via ROS2.",
        seed=42,
        object_init_pos=(0.48, -0.18, 0.025),
        goal_pos=(0.48, 0.18, 0.025),
        max_episode_steps=220,
    )

    # 启动独立子进程作为非侵入式算法节点（仅通过 ROS2 话题通信）
    agent_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "simeval_robo.policies.cli_agent",
            "--bridge",
            "ros2",
            "--policy",
            "baseline",
            "--max-episodes",
            "1",
        ]
    )

    backend = KinematicLocalBackend()
    bridge = ROS2NonInvasiveBridge(connect_timeout_s=20.0, step_timeout_s=5.0)
    try:
        traj = bridge.run_episode(backend, scenario, policy=None, record_snapshots=True)
        agent_rc = agent_proc.wait(timeout=15.0)
    finally:
        if agent_proc.poll() is None:
            agent_proc.terminate()
        bridge.close()
        backend.close()

    assert agent_rc == 0
    assert traj.task_success, f"ROS2 闭环预期成功，实际终止原因={traj.terminated_reason}"
    assert traj.policy_name == BaselineIKPickPlacePolicy.name


def test_isaac_sim_franka_obstacle_snapshot_and_camera():
    """验证 IsaacSimBackend 的 Franka 7-DoF 观测、RGB-D 采集、动态障碍碰撞与快照确定性。"""
    if not _has_module("isaacsim"):
        pytest.skip("当前环境未安装 isaacsim，跳过 Isaac Sim 后端集成测试")

    from simeval_robo.backends.isaac_sim_backend import IsaacSimBackend

    sc = ScenarioConfig(
        name="isaac_obstacle_and_snapshot",
        instruction="Verify obstacle collision, RGB-D camera, and snapshot determinism.",
        seed=11,
        obstacles=[ObstacleSpec("barrier", center=(0.48, 0.0, 0.08), size=(0.10, 0.10, 0.16))],
        perception_noise_std_m=0.0,
    )

    backend = IsaacSimBackend(headless=True, enable_camera=True)
    try:
        obs0 = backend.reset(sc)
        assert len(obs0.joint_positions) == 7
        assert obs0.rgb_summary is not None
        rgb = backend.get_latest_rgb()
        assert rgb is not None and rgb.shape == (480, 640, 3)

        # 直接指令末端进入障碍物中心，验证碰撞事件上报
        for step in range(25):
            backend.step(
                ControlAction(
                    seq_id=step,
                    mode=ControlMode.EEF_POSE,
                    target_eef_pos=[0.48, 0.0, 0.08],
                    target_eef_rpy=[0.0, float(np.pi), 0.0],
                    gripper_target=1.0,
                )
            )
        gt = backend.get_ground_truth()
        assert any("barrier" in ev for ev in gt.collision_events)

        # 验证快照导出与恢复后状态一致性
        snap = backend.export_snapshot()
        cmd = ControlAction(
            seq_id=26,
            mode=ControlMode.EEF_POSE,
            target_eef_pos=[0.45, 0.10, 0.25],
            target_eef_rpy=[0.0, float(np.pi), 0.0],
            gripper_target=1.0,
        )
        obs_1 = backend.step(cmd)
        backend.restore_snapshot(snap)
        obs_2 = backend.step(cmd)
        assert np.allclose(obs_1.joint_positions, obs_2.joint_positions, atol=1e-2)
        assert np.allclose(obs_1.detected_object_pos, obs_2.detected_object_pos, atol=1e-2)
    finally:
        backend.close()
