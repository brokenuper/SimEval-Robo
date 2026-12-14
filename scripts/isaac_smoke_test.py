"""NVIDIA Isaac Sim 4.5.0 无头冒烟测试脚本：验证 Franka Panda 控制与俯视 RGB 相机出图。"""

import json
import os
import time

from isaacsim import SimulationApp

# SimulationApp 必须在导入任何 isaacsim / omni / pxr 模块之前初始化
simulation_app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import UsdLux  # noqa: E402

try:
    from isaacsim.core.api import World  # noqa: E402
    from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid  # noqa: E402
    from isaacsim.core.utils.rotations import euler_angles_to_quat  # noqa: E402
    from isaacsim.core.utils.types import ArticulationAction  # noqa: E402
    from isaacsim.robot.manipulators.examples.franka import Franka  # noqa: E402
    from isaacsim.sensors.camera import Camera  # noqa: E402
    from isaacsim.storage.native import get_assets_root_path  # noqa: E402
except ImportError:
    from omni.isaac.core import World  # noqa: E402
    from omni.isaac.core.objects import DynamicCuboid, FixedCuboid  # noqa: E402
    from omni.isaac.core.utils.nucleus import get_assets_root_path  # noqa: E402
    from omni.isaac.core.utils.rotations import euler_angles_to_quat  # noqa: E402
    from omni.isaac.core.utils.types import ArticulationAction  # noqa: E402
    from omni.isaac.franka import Franka  # noqa: E402
    from omni.isaac.sensor import Camera  # noqa: E402


def main():
    out_dir = "outputs/isaac_smoke"
    os.makedirs(out_dir, exist_ok=True)

    assets_root = get_assets_root_path()
    assert assets_root is not None, "get_assets_root_path() 返回 None，请检查资产源与网络配置。"

    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    # 添加穹顶光源，避免无头相机渲染结果全黑
    dome_light = UsdLux.DomeLight.Define(world.stage, "/World/DomeLight")
    dome_light.CreateIntensityAttr(1000.0)

    # 桌面顶面位于 z=0.0（厚度 0.04m，中心在 z=-0.02m）
    world.scene.add(
        FixedCuboid(
            prim_path="/World/Table",
            name="table",
            position=np.array([0.45, 0.0, -0.02], dtype=float),
            scale=np.array([0.9, 1.0, 0.04], dtype=float),
            color=np.array([0.55, 0.57, 0.60], dtype=float),
        )
    )

    # 桌面红色目标方块
    world.scene.add(
        DynamicCuboid(
            prim_path="/World/TargetCube",
            name="target_cube",
            position=np.array([0.48, -0.15, 0.025], dtype=float),
            size=0.05,
            color=np.array([0.85, 0.15, 0.15], dtype=float),
        )
    )

    franka = world.scene.add(Franka(prim_path="/World/Franka", name="franka"))

    # Isaac Sim Camera 默认朝向世界 +X，绕 Y 轴俯仰 +90 度后垂直俯视桌面（-Z）
    camera = Camera(
        prim_path="/World/OverheadCamera",
        position=np.array([0.38, 0.0, 1.35], dtype=float),
        frequency=20,
        resolution=(640, 480),
        orientation=euler_angles_to_quat(np.array([0.0, 90.0, 0.0]), degrees=True),
    )

    world.reset()
    camera.initialize()

    # 预热物理引擎与渲染管线
    for _ in range(15):
        world.step(render=True)

    q0 = np.asarray(franka.get_joint_positions(), dtype=float)
    assert len(q0) == 9, f"Franka 应有 9 个关节（7 臂 + 2 指），当前为 {len(q0)}"
    eef_pos0, _ = franka.end_effector.get_world_pose()
    eef_pos0 = np.asarray(eef_pos0, dtype=float)
    assert float(np.linalg.norm(eef_pos0)) > 0.1, f"末端初始位姿异常: {eef_pos0}"

    # 对 0 号关节施加 +0.25 rad 偏移并闭合夹爪，同时测算含渲染步进帧率
    arm_target = q0[:7].copy()
    arm_target[0] += 0.25
    franka.gripper.close()

    t_start = time.perf_counter()
    num_steps = 30
    for _ in range(num_steps):
        franka.apply_action(
            ArticulationAction(joint_positions=arm_target, joint_indices=np.arange(7))
        )
        world.step(render=True)
    elapsed_s = max(time.perf_counter() - t_start, 1e-6)

    q1 = np.asarray(franka.get_joint_positions(), dtype=float)
    eef_pos1, _ = franka.end_effector.get_world_pose()
    eef_pos1 = np.asarray(eef_pos1, dtype=float)
    joint_delta = float(np.linalg.norm(q1 - q0))
    assert joint_delta > 0.05, f"Franka 关节位移过小: ||q1 - q0|| = {joint_delta:.4f}"

    # 读取俯视相机 RGBA 帧，若首帧未就绪则多步进几帧
    rgba = camera.get_rgba()
    for _ in range(5):
        if rgba is not None and rgba.size > 0:
            break
        world.step(render=True)
        rgba = camera.get_rgba()

    assert rgba is not None and rgba.size > 0, "相机返回空图像帧。"
    assert rgba.shape[:2] == (480, 640), f"相机分辨率不符合预期: {rgba.shape}"

    rgb_arr = rgba[..., :3]
    if np.issubdtype(rgb_arr.dtype, np.floating) and float(np.max(rgb_arr)) <= 1.0:
        rgb_u8 = np.clip(rgb_arr * 255.0, 0.0, 255.0).astype(np.uint8)
    else:
        rgb_u8 = np.clip(rgb_arr, 0, 255).astype(np.uint8)

    rgb_std = float(rgb_u8.astype(float).std())
    assert rgb_std > 1.0, f"渲染图像疑似全黑或纯色（std={rgb_std:.3f}）。"

    img_path = os.path.join(out_dir, "overhead_rgb.png")
    Image.fromarray(rgb_u8).save(img_path)
    os.chmod(img_path, 0o644)

    summary = {
        "status": "PASS",
        "assets_root": assets_root,
        "dof_count": int(len(q0)),
        "q0": [round(float(v), 4) for v in q0],
        "q1": [round(float(v), 4) for v in q1],
        "joint_delta_norm": round(joint_delta, 4),
        "eef_pos0": [round(float(v), 4) for v in eef_pos0],
        "eef_pos1": [round(float(v), 4) for v in eef_pos1],
        "camera_shape": list(rgba.shape),
        "rgb_std": round(rgb_std, 3),
        "step_fps": round(num_steps / elapsed_s, 2),
        "image_path": img_path,
    }

    json_path = os.path.join(out_dir, "smoke_result.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    os.chmod(json_path, 0o644)

    print(json.dumps(summary, indent=2))
    simulation_app.close()


if __name__ == "__main__":
    main()
