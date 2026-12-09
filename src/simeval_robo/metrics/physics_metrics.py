"""Layer 1: Deterministic physics, kinematics, and control-quality metrics."""

from __future__ import annotations

import numpy as np

from simeval_robo.core.types import EpisodeTrajectory, PhysicsMetrics


def compute_physics_metrics(trajectory: EpisodeTrajectory) -> PhysicsMetrics:
    """Compute deterministic Layer-1 evaluation metrics from an EpisodeTrajectory."""
    records = trajectory.records
    scenario = trajectory.scenario

    if not records:
        return PhysicsMetrics(
            task_success=False,
            goal_position_error_m=999.0,
            grasp_achieved=False,
            grasp_drop_count=0,
            grasp_stability_score=0.0,
            trajectory_length_m=0.0,
            optimal_path_length_m=0.0,
            path_efficiency=0.0,
            trajectory_jerk_rms=0.0,
            collision_count=0,
            joint_limit_violations=0,
            avg_control_latency_ms=0.0,
            p95_control_latency_ms=0.0,
            steps_taken=0,
            completion_time_s=0.0,
        )

    eef_positions = np.array([r.ground_truth.eef_pos for r in records], dtype=float)
    obj_positions = np.array([r.ground_truth.object_pos for r in records], dtype=float)
    goal_pos = np.asarray(scenario.goal_pos, dtype=float)

    final_obj = obj_positions[-1]
    goal_error_m = float(np.linalg.norm(final_obj - goal_pos))

    # Grasp stability & premature/in-flight drop detection
    grasp_flags = [r.ground_truth.is_grasped for r in records]
    grasp_achieved = any(grasp_flags)
    drop_count = 0
    for i in range(1, len(records)):
        if records[i - 1].ground_truth.is_grasped and not records[i].ground_truth.is_grasped:
            dist_to_goal = float(np.linalg.norm(obj_positions[i] - goal_pos))
            if dist_to_goal > scenario.goal_tolerance_m * 1.5:
                drop_count += 1

    total_slip = float(sum(r.ground_truth.slip_distance_m for r in records))
    if not grasp_achieved:
        grasp_stability_score = 0.0
    else:
        grasp_stability_score = float(np.clip(100.0 - drop_count * 35.0 - total_slip * 500.0, 0.0, 100.0))

    # Path length and efficiency
    if len(eef_positions) >= 2:
        diffs = np.diff(eef_positions, axis=0)
        traj_len = float(np.sum(np.linalg.norm(diffs, axis=1)))
    else:
        traj_len = 0.0

    start_eef = eef_positions[0]
    init_obj = obj_positions[0]
    clearance_extra = 0.18 if scenario.obstacles else 0.10
    opt_len = (
        float(np.linalg.norm(init_obj - start_eef))
        + clearance_extra * 2.0
        + float(np.linalg.norm(goal_pos - init_obj))
    )
    path_efficiency = float(np.clip(opt_len / max(traj_len, 1e-4), 0.0, 1.0))

    # Jerk RMS (3rd derivative of EEF position)
    dt = max(scenario.dt_ctrl, 1e-4)
    if len(eef_positions) >= 4:
        vel = np.diff(eef_positions, axis=0) / dt
        acc = np.diff(vel, axis=0) / dt
        jerk = np.diff(acc, axis=0) / dt
        jerk_norms = np.linalg.norm(jerk, axis=1)
        jerk_rms = float(np.sqrt(np.mean(jerk_norms ** 2)))
    else:
        jerk_rms = 0.0

    collision_count = sum(1 for r in records if len(r.ground_truth.collision_events) > 0)
    joint_limit_violations = sum(1 for r in records if r.ground_truth.joint_limit_violated)

    latencies = np.array([r.control_latency_ms for r in records], dtype=float)
    avg_lat = float(np.mean(latencies))
    p95_lat = float(np.percentile(latencies, 95))

    return PhysicsMetrics(
        task_success=trajectory.task_success,
        goal_position_error_m=round(goal_error_m, 5),
        grasp_achieved=grasp_achieved,
        grasp_drop_count=drop_count,
        grasp_stability_score=round(grasp_stability_score, 2),
        trajectory_length_m=round(traj_len, 4),
        optimal_path_length_m=round(opt_len, 4),
        path_efficiency=round(path_efficiency, 4),
        trajectory_jerk_rms=round(jerk_rms, 3),
        collision_count=collision_count,
        joint_limit_violations=joint_limit_violations,
        avg_control_latency_ms=round(avg_lat, 4),
        p95_control_latency_ms=round(p95_lat, 4),
        steps_taken=len(records),
        completion_time_s=round(records[-1].ground_truth.sim_time_s, 4),
    )
