"""仿真后端统一抽象接口：屏蔽底层物理引擎差异（Isaac Sim / 本地轻量后端）。"""

from abc import ABC, abstractmethod


class SimBackend(ABC):
    """所有仿真后端必须实现的统一契约。"""

    name = "base"

    @abstractmethod
    def reset(self, scenario):
        """按给定 ScenarioConfig 确定性重置仿真场景，返回初始观测帧。"""

    @abstractmethod
    def step(self, action):
        """执行一条控制指令并推进一个控制周期（含若干物理子步），返回新观测帧。"""

    @abstractmethod
    def get_observation(self):
        """获取暴露给外部算法的传感器观测（含可配置的观测噪声）。"""

    @abstractmethod
    def get_ground_truth(self):
        """获取仿真器内部物理真值（对算法隐藏，仅供评测与录制使用）。"""

    @abstractmethod
    def export_snapshot(self):
        """导出当前完整物理与随机数状态，用于失败帧精确复现。"""

    @abstractmethod
    def restore_snapshot(self, snapshot):
        """从导出的快照字典恢复仿真状态，返回恢复后的观测帧。"""

    def close(self):
        """释放仿真资源。"""
        return None
