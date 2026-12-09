# SimEval-Robo 仿真评测报告 — `pick_place_obstacle_stress_v1`

- **测试集用例总数**: 3
- **任务成功率**: 3/3 (100.0%)
- **平均综合评分 (Composite Score)**: 96.31 / 100.0

## 分用例明细

| 用例名称 | Seed | 策略 | 成功 | 目标误差 (mm) | 路径效率 | 碰撞 | AI 评分 | 归因分类 | 综合分 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| obstacle_mid_table | 7 | baseline_ik_pick_place | PASS | 1.2 | 0.84 | 0 | 97.6 | `SUCCESS` | **96.7** |
| obstacle_mid_table | 8 | baseline_ik_pick_place | PASS | 1.5 | 0.85 | 0 | 97.7 | `SUCCESS` | **96.9** |
| high_noise_perception_stress | 99 | baseline_ik_pick_place | PASS | 3.0 | 0.74 | 0 | 97.4 | `SUCCESS` | **95.3** |

## AI 行为诊断与改进建议

### `obstacle_mid_table` (seed=7, mode=heuristic_offline)
- **诊断摘要**: 任务成功完成（目标误差 1.2 mm，路径效率 0.84，零碰撞）。
- **分项得分**: 指令对齐 `100.0` | 接近策略 `95.0` | 动作自然度 `94.4` | 安全意识 `100.0`

### `obstacle_mid_table` (seed=8, mode=heuristic_offline)
- **诊断摘要**: 任务成功完成（目标误差 1.5 mm，路径效率 0.85，零碰撞）。
- **分项得分**: 指令对齐 `100.0` | 接近策略 `95.0` | 动作自然度 `94.7` | 安全意识 `100.0`

### `high_noise_perception_stress` (seed=99, mode=heuristic_offline)
- **诊断摘要**: 任务成功完成（目标误差 3.0 mm，路径效率 0.74，零碰撞）。
- **分项得分**: 指令对齐 `100.0` | 接近策略 `95.0` | 动作自然度 `93.5` | 安全意识 `100.0`
