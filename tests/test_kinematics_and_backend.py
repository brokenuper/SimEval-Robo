import numpy as np

from simeval_robo.backends.kinematic_local import KinematicLocalBackend
from simeval_robo.core.kinematics import forward_kinematics, solve_ik_dls
from simeval_robo.core.types import ControlAction, ControlMode, ObstacleSpec, ScenarioConfig


def test_fk_ik_top_down_tabletop_convergence():
    targets = [
        [0.48, -0.18, 0.03],
        [0.48, 0.18, 0.03],
        [0.58, -0.20, 0.15],
        [0.40, 0.22, 0.22],
    ]
    for tgt in targets:
        q_sol, pos_err, ok = solve_ik_dls(tgt)
        assert ok, f"IK failed for {tgt}, err={pos_err}"
        fk_pos, fk_rot = forward_kinematics(q_sol)
        assert np.linalg.norm(fk_pos - np.asarray(tgt)) < 2e-3
        # Tool +Z should point downward (-Z world)
        assert fk_rot[2, 2] < -0.95


def test_backend_obstacle_collision_and_snapshot_determinism():
    sc = ScenarioConfig(
        name="collision_check",
        instruction="Test collision and snapshot",
        seed=11,
        obstacles=[ObstacleSpec("barrier", center=(0.48, 0.0, 0.08), size=(0.10, 0.10, 0.16))],
        perception_noise_std_m=0.0,
    )
    backend = KinematicLocalBackend()
    backend.reset(sc)

    # Command directly into obstacle center -> must trigger collision event
    for step in range(20):
        backend.step(
            ControlAction(
                seq_id=step,
                mode=ControlMode.EEF_POSE,
                target_eef_pos=[0.48, 0.0, 0.08],
                gripper_target=1.0,
            )
        )
    gt = backend.get_ground_truth()
    assert any("barrier" in ev for ev in gt.collision_events)

    # Snapshot determinism check
    snap = backend.export_snapshot()
    obs_after_1 = backend.step(
        ControlAction(seq_id=21, mode=ControlMode.EEF_POSE, target_eef_pos=[0.45, 0.10, 0.25], gripper_target=1.0)
    )
    backend.restore_snapshot(snap)
    obs_after_2 = backend.step(
        ControlAction(seq_id=21, mode=ControlMode.EEF_POSE, target_eef_pos=[0.45, 0.10, 0.25], gripper_target=1.0)
    )
    assert np.allclose(obs_after_1.joint_positions, obs_after_2.joint_positions)
    assert np.allclose(obs_after_1.detected_object_pos, obs_after_2.detected_object_pos)
