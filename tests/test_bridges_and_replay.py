import numpy as np

from simeval_robo.backends.kinematic_local import KinematicLocalBackend
from simeval_robo.bridge.local_bridge import LocalNonInvasiveBridge
from simeval_robo.bridge.socket_bridge import SocketNonInvasiveBridge
from simeval_robo.core.types import ScenarioConfig
from simeval_robo.policies import BaselineIKPickPlacePolicy
from simeval_robo.recorder import load_trajectory, replay_from_step, save_trajectory


def test_local_bridge_closed_loop_pick_and_place():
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
    assert traj.task_success, f"Expected success, got reason={traj.terminated_reason}"
    final_obj = np.asarray(traj.records[-1].ground_truth.object_pos)
    assert np.linalg.norm(final_obj - np.asarray(sc.goal_pos)) <= sc.goal_tolerance_m


def test_socket_tcp_bridge_and_flight_recorder_replay(tmp_path):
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

    rec_file = tmp_path / "episode.json"
    save_trajectory(traj, rec_file)
    loaded = load_trajectory(rec_file)
    assert len(loaded.records) == len(traj.records)

    # Replay deterministically from mid-episode snapshot
    mid = len(loaded.records) // 2
    replayed = replay_from_step(KinematicLocalBackend(), loaded, start_step=mid)
    assert replayed.task_success
    assert np.allclose(
        replayed.records[-1].ground_truth.object_pos,
        traj.records[-1].ground_truth.object_pos,
        atol=1e-5,
    )
