"""本地通信桥、TCP 跨进程通信桥与飞行记录仪断点回放单元测试。"""

import os
import numpy as np

from simeval_robo.backends.kinematic_local import KinematicLocalBackend
from simeval_robo.bridge.local_bridge import LocalNonInvasiveBridge
from simeval_robo.bridge.socket_bridge import SocketNonInvasiveBridge
from simeval_robo.core.types import ScenarioConfig
from simeval_robo.policies import BaselineIKPickPlacePolicy
from simeval_robo.recorder import load_trajectory, replay_from_step, save_trajectory


def test_local_bridge_closed_loop_pick_and_place():
    """验证进程内通信桥驱动基线策略完成标准抓取放置闭环。"""
    sc = ScenarioConfig(
        name="local_pick_place",
        instruction="Pick and place cube",
        seed=42,
        object_init_pos=(0.48, -0.18, 0.025),
        goal_pos=(0.48, 0.18, 0.025),
        max_episode_steps=220,
    )
    backend = KinematicLocalBackend()
    bridge = LocalNonInvasiveBridge()
    policy = BaselineIKPickPlacePolicy()

    traj = bridge.run_episode(backend, sc, policy, record_snapshots=True)
    assert traj.task_success, f"预期成功，实际终止原因={traj.terminated_reason}"
    final_obj = np.asarray(traj.records[-1].ground_truth.object_pos)
    assert np.linalg.norm(final_obj - np.asarray(sc.goal_pos)) <= sc.goal_tolerance_m


def test_socket_tcp_bridge_and_flight_recorder_replay(tmp_path):
    """验证 TCP 通信桥闭环以及从回合中段快照确定性复现最终位置。"""
    sc = ScenarioConfig(
        name="socket_pick_place",
        instruction="Pick and place over TCP",
        seed=7,
        object_init_pos=(0.50, -0.16, 0.025),
        goal_pos=(0.46, 0.16, 0.025),
        max_episode_steps=220,
    )
    backend = KinematicLocalBackend()
    bridge = SocketNonInvasiveBridge()
    policy = BaselineIKPickPlacePolicy()

    traj = bridge.run_episode(backend, sc, policy, record_snapshots=True)
    assert traj.task_success

    rec_file = os.path.join(str(tmp_path), "episode.json")
    save_trajectory(traj, rec_file)
    loaded = load_trajectory(rec_file)
    assert len(loaded.records) == len(traj.records)

    # 从中间帧快照恢复并重放，最终物体坐标应与原轨迹一致
    mid = len(loaded.records) // 2
    replayed = replay_from_step(KinematicLocalBackend(), loaded, start_step=mid)
    assert replayed.task_success
    assert np.allclose(
        replayed.records[-1].ground_truth.object_pos,
        traj.records[-1].ground_truth.object_pos,
        atol=1e-5,
    )
