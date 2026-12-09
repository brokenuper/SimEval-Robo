"""YAML test-suite loader and scenario expansion utilities."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple
import yaml

from simeval_robo.core.types import ObstacleSpec, ScenarioConfig, SyncMode


def load_scenario_suite(yaml_path: str | Path) -> Tuple[str, str, List[ScenarioConfig]]:
    """Load a YAML suite file and expand multi-seed scenarios into concrete ScenarioConfig items."""
    path = Path(yaml_path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    suite_name = str(raw.get("suite_name", path.stem))
    default_backend = str(raw.get("default_backend", "kinematic_local"))
    dt_sim = float(raw.get("dt_sim", 1.0 / 60.0))
    dt_ctrl = float(raw.get("dt_ctrl", 0.05))
    max_steps = int(raw.get("max_episode_steps", 240))
    sync_mode = SyncMode(str(raw.get("sync_mode", SyncMode.LOCKSTEP.value)))

    configs: List[ScenarioConfig] = []
    for item in raw.get("scenarios", []):
        seeds = item.get("seeds", [42])
        obstacles = [
            ObstacleSpec(
                name=str(obs["name"]),
                center=tuple(float(v) for v in obs["center"]),  # type: ignore[arg-type]
                size=tuple(float(v) for v in obs["size"]),      # type: ignore[arg-type]
            )
            for obs in item.get("obstacles", [])
        ]
        dr = item.get("domain_randomization", {}) or {}
        pos_jitter = float(dr.get("pos_jitter_m", 0.0))

        for seed in seeds:
            configs.append(
                ScenarioConfig(
                    name=str(item["name"]),
                    instruction=str(item.get("instruction", "Pick and place the target object.")),
                    seed=int(seed),
                    object_init_pos=tuple(float(v) for v in item["object_init_pos"]),  # type: ignore[arg-type]
                    object_size=float(item.get("object_size", 0.05)),
                    goal_pos=tuple(float(v) for v in item["goal_pos"]),  # type: ignore[arg-type]
                    goal_tolerance_m=float(item.get("goal_tolerance_m", 0.045)),
                    obstacles=obstacles,
                    perception_noise_std_m=float(item.get("perception_noise_std_m", 0.002)),
                    action_delay_steps=int(item.get("action_delay_steps", 0)),
                    pos_jitter_m=pos_jitter,
                    dt_sim=dt_sim,
                    dt_ctrl=dt_ctrl,
                    max_episode_steps=max_steps,
                    sync_mode=sync_mode,
                )
            )
    return suite_name, default_backend, configs
