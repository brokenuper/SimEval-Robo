# SimEval-Robo 仿真评测报告 — `pick_place_standard_v1`

- **测试集用例总数**: 3
- **任务成功率**: 0/3 (0.0%)
- **平均综合评分 (Composite Score)**: 20.45 / 100.0

## 分用例明细

| 用例名称 | Seed | 策略 | 成功 | 目标误差 (mm) | 路径效率 | 碰撞 | AI 评分 | 归因分类 | 综合分 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| std_center_to_right | 42 | flawed_premature_grasp | FAIL | 361.9 | 0.05 | 0 | 32.8 | `PREMATURE_GRASP` | **20.9** |
| std_center_to_right | 43 | flawed_premature_grasp | FAIL | 373.7 | 0.05 | 0 | 32.8 | `PREMATURE_GRASP` | **20.4** |
| std_far_reach_diagonal | 101 | flawed_premature_grasp | FAIL | 469.3 | 0.04 | 0 | 31.6 | `PREMATURE_GRASP` | **20.0** |

## AI 行为诊断与改进建议

### `std_center_to_right` (seed=42, mode=heuristic_offline)
- **诊断摘要**: 夹爪在距离物体较远时提前闭合（240 步），导致空抓失败。
- **分项得分**: 指令对齐 `22.0` | 接近策略 `20.5` | 动作自然度 `0.0` | 安全意识 `100.0`
- **改进建议**:
  - 增加末端位置收敛判据（dist < 0.025 m 且速度收敛）后再触发夹爪闭合。
  - 轨迹 Jerk RMS 偏高（2699.7 m/s^3），建议加入梯形/S 曲线速度规划。

### `std_center_to_right` (seed=43, mode=heuristic_offline)
- **诊断摘要**: 夹爪在距离物体较远时提前闭合（240 步），导致空抓失败。
- **分项得分**: 指令对齐 `22.0` | 接近策略 `20.4` | 动作自然度 `0.0` | 安全意识 `100.0`
- **改进建议**:
  - 增加末端位置收敛判据（dist < 0.025 m 且速度收敛）后再触发夹爪闭合。
  - 轨迹 Jerk RMS 偏高（2716.1 m/s^3），建议加入梯形/S 曲线速度规划。

### `std_far_reach_diagonal` (seed=101, mode=heuristic_offline)
- **诊断摘要**: 夹爪在距离物体较远时提前闭合（240 步），导致空抓失败。
- **分项得分**: 指令对齐 `22.0` | 接近策略 `15.7` | 动作自然度 `0.0` | 安全意识 `100.0`
- **改进建议**:
  - 增加末端位置收敛判据（dist < 0.025 m 且速度收敛）后再触发夹爪闭合。
  - 轨迹 Jerk RMS 偏高（3320.4 m/s^3），建议加入梯形/S 曲线速度规划。
