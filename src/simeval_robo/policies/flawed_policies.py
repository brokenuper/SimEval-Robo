"""缺陷策略示例：用于验证 AI 失败归因分类与回归测试检出能力。"""

import numpy as np

from simeval_robo.bridge.base import AgentPolicy
from simeval_robo.core.types import ControlAction, ControlMode


class FlawedPrematureGraspPolicy(AgentPolicy):
    """未下探到位即提前闭合夹爪、且忽略避障高度的缺陷策略。"""

    name = "flawed_premature_grasp"

    def act(self, obs):
        obj = np.asarray(obs.detected_object_pos, dtype=float)
        goal = np.asarray(obs.goal_pos, dtype=float)

        # 低空直飞目标并全程提前闭合夹爪，必然导致空抓
        target = np.array([obj[0], obj[1], obj[2] + 0.09], dtype=float)
        if np.linalg.norm(np.asarray(obs.eef_pos)[:2] - obj[:2]) < 0.08:
            target = np.array([goal[0], goal[1], goal[2] + 0.06], dtype=float)

        return ControlAction(
            seq_id=obs.seq_id,
            mode=ControlMode.EEF_POSE,
            target_eef_pos=target.tolist(),
            target_eef_rpy=[0.0, float(np.pi), 0.0],
            gripper_target=0.0,
        )
