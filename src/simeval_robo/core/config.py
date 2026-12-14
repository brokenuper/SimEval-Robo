"""YAML 场景测试集解析模块：将多随机种子声明展开为具体 ScenarioConfig 列表。"""

import os
import yaml

from simeval_robo.core.types import ScenarioConfig


def load_scenario_suite(yaml_path):
    """读取 YAML 测试集文件，返回 (suite_name, default_backend, scenarios)。"""
    with open(yaml_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    default_name = os.path.splitext(os.path.basename(yaml_path))[0]
    suite_name = raw.get("suite_name", default_name)
    default_backend = raw.get("default_backend", "kinematic_local")

    # 读取测试集全局时钟与同步参数
    shared_fields = {
        "dt_sim": raw.get("dt_sim", 1.0 / 60.0),
        "dt_ctrl": raw.get("dt_ctrl", 0.05),
        "max_episode_steps": raw.get("max_episode_steps", 240),
        "sync_mode": raw.get("sync_mode", "lockstep"),
    }

    configs = []
    for item in raw.get("scenarios", []):
        dr = item.get("domain_randomization") or {}
        seeds = item.get("seeds", [42])
        for seed in seeds:
            merged = dict(shared_fields)
            merged.update(item)
            merged["seed"] = seed
            merged["pos_jitter_m"] = dr.get("pos_jitter_m", 0.0)
            configs.append(ScenarioConfig.from_dict(merged))

    return suite_name, default_backend, configs
