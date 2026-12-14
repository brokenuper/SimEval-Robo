"""仿真后端注册与创建工厂模块。"""

from simeval_robo.backends.base import SimBackend
from simeval_robo.backends.isaac_sim_backend import IsaacSimBackend
from simeval_robo.backends.kinematic_local import KinematicLocalBackend


def create_backend(name="kinematic_local", **kwargs):
    """按名称创建仿真后端实例，支持本地运动学后端与 Isaac Sim 后端。"""
    key = name.strip().lower()
    if key in ("kinematic_local", "local"):
        return KinematicLocalBackend()
    if key in ("isaac_sim", "isaac"):
        return IsaacSimBackend(**kwargs)
    raise ValueError(f"未知的仿真后端名称: {name}")


__all__ = ["SimBackend", "KinematicLocalBackend", "IsaacSimBackend", "create_backend"]
