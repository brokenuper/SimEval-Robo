"""非侵入式算法策略（AgentPolicy）与通信桥（AlgorithmBridge）基础契约。"""

from abc import ABC, abstractmethod
import numpy as np


class AgentPolicy(ABC):
    """被测算法（Algorithm Under Test）的纯接口定义。

    策略仅接收 AgentObservation 并返回 ControlAction，不直接依赖任何仿真后端实例。
    """

    name = "unnamed_policy"

    def reset(self, instruction=""):
        """回合开始时重置算法内部状态。"""
        return None

    @abstractmethod
    def act(self, obs):
        """根据当前观测帧计算单步控制指令。"""


class AlgorithmBridge(ABC):
    """驱动仿真后端与解耦算法进行闭环交互的通信桥抽象基类。"""

    @abstractmethod
    def run_episode(self, backend, scenario, policy, record_snapshots=True):
        """运行单个完整评测回合，返回记录好的 EpisodeTrajectory。"""

    def close(self):
        """释放通信桥持有的网络或 ROS2 节点资源。"""
        return None


def check_episode_completion(gt, scenario, stable_counter, required_stable_steps=8):
    """判断物体是否已稳定放置到目标区域：需松开夹爪、落入容差内且连续保持若干步。"""
    dist_goal = float(np.linalg.norm(np.asarray(gt.object_pos) - np.asarray(gt.goal_pos)))
    is_released_at_goal = (not gt.is_grasped) and dist_goal <= scenario.goal_tolerance_m and gt.gripper_opening > 0.5
    if is_released_at_goal:
        stable_counter += 1
        if stable_counter >= required_stable_steps:
            return True, stable_counter, "goal_reached_stable"
    else:
        stable_counter = 0
    return False, stable_counter, "running"
