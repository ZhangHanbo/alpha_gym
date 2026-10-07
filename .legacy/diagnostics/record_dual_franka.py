"""Record real dual Franka motion with Isaac Sim 5.1, CPU PhysX and RTX RGB.

Run in Isaac's Python environment. This is a standalone scene recording,
not a remote-RPC or manipulation-task success test. No test doubles are used.
API references:
https://docs.isaacsim.omniverse.nvidia.com/5.1.0/core_api_tutorials/tutorial_core_adding_manipulator.html
https://docs.isaacsim.omniverse.nvidia.com/5.1.0/sensors/isaacsim_sensors_camera.html
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=20)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()
    if args.seconds < 1 or args.fps < 1 or 240 % args.fps:
        parser.error("seconds must be positive; fps must divide 240")
    args.output.mkdir(parents=True, exist_ok=True)
    version = importlib.metadata.version("isaacsim")
    if version.split(".")[:3] != ["5", "1", "0"]:
        raise RuntimeError(f"This recorder targets Isaac 5.1.0, installed: {version}")

    from isaacsim import SimulationApp

    sys.argv = sys.argv[:1]
    app = SimulationApp(
        {
            "headless": not args.gui,
            "renderer": "RayTracedLighting",
            "width": args.width,
            "height": args.height,
            "anti_aliasing": 3,
            "limit_cpu_threads": 16,
            "extra_args": ["--/app/vulkan=false"] if sys.platform == "win32" else [],
        }
    )
    try:
        import imageio.v2 as imageio
        import numpy as np
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
        from isaacsim.core.utils.types import ArticulationAction
        from isaacsim.robot.manipulators.examples.franka import Franka
        from isaacsim.sensors.camera import Camera
        from PIL import Image, ImageDraw, ImageFont
        from pxr import Gf, UsdLux

        world = World(
            physics_dt=1 / 240,
            rendering_dt=1 / args.fps,
            stage_units_in_meters=1.0,
            backend="numpy",
            device="cpu",
        )
        physics = world.get_physics_context()
        physics.enable_gpu_dynamics(False)
        physics.set_broadphase_type("MBP")
        assert physics.device == "cpu" and not physics.use_gpu_sim
        world.scene.add_default_ground_plane()
        light = UsdLux.DomeLight.Define(world.stage, "/World/Light")
        light.CreateIntensityAttr(1400.0)
        world.scene.add(
            FixedCuboid(
                prim_path="/World/Table",
                name="table",
                position=np.array([0.35, 0, 0.25]),
                scale=np.array([1.65, 2.0, 0.5]),
                size=1.0,
                color=np.array([0.24, 0.28, 0.33]),
            )
        )
        robots = []
        for name, y, color in [("left", -0.48, [0.15, 0.45, 0.95]), ("right", 0.48, [0.95, 0.3, 0.12])]:
            robot = world.scene.add(
                Franka(
                    prim_path=f"/World/Franka_{name}",
                    name=f"franka_{name}",
                    position=np.array([0, y, 0.5]),
                    end_effector_prim_name="panda_hand",
                    gripper_open_position=np.array([0.04, 0.04]),
                    gripper_closed_position=np.zeros(2),
                )
            )
            robots.append(robot)
            world.scene.add(
                DynamicCuboid(
                    prim_path=f"/World/Cube_{name}",
                    name=f"cube_{name}",
                    position=np.array([0.55, y, 0.65]),
                    scale=np.full(3, 0.06),
                    size=1.0,
                    color=np.array(color),
                    mass=0.1,
                )
            )
        camera = Camera(
            prim_path="/World/Camera", name="overview", resolution=(args.width, args.height), frequency=-1
        )
        eye, target = Gf.Vec3d(2.35, 2.2, 1.9), Gf.Vec3d(0.3, 0, 0.9)
        rotation = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse().ExtractRotationQuat()
        camera.set_world_pose(
            position=np.array(eye),
            orientation=np.r_[rotation.GetReal(), np.array(rotation.GetImaginary())],
            camera_axes="usd",
        )
        camera.set_horizontal_aperture(0.036)
        camera.set_focal_length(0.035)
        world.reset()
        camera.initialize()
        home = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
        indices = []
        for robot in robots:
            order = np.array(
                [robot.get_dof_index(f"panda_joint{i}") for i in range(1, 8)]
                + [robot.get_dof_index(f"panda_finger_joint{i}") for i in (1, 2)]
            )
            indices.append(order)
            robot.set_joint_positions(np.r_[home, 0.04, 0.04], joint_indices=order)
            robot.set_joint_velocities(np.zeros(robot.num_dof))
            robot.apply_action(
                ArticulationAction(joint_positions=np.r_[home, 0.04, 0.04], joint_indices=order)
            )
        for _ in range(120):
            world.step(render=True)

        def capture():
            before = world.current_time_step_index
            # Flush RTX's rendering pipeline at the same physical instant.
            for _ in range(3):
                world.render()
            assert world.current_time_step_index == before
            frame = camera.get_current_frame(clone=True)
            rgb = np.asarray(frame.get("rgb"))
            if rgb.shape != (args.height, args.width, 4) or rgb.dtype != np.uint8:
                raise RuntimeError(f"Invalid actual camera frame: {rgb.shape}, {rgb.dtype}")
            if rgb[:, :, :3].std() < 3:
                raise RuntimeError("Actual camera image is empty or uniform")
            return rgb[:, :, :3].copy(), frame.get("rendering_time")

        first, _ = capture()
        Image.fromarray(first).save(args.output / "first_frame.png")
        font_path = (
            Path("C:/Windows/Fonts/consola.ttf")
            if platform.system() == "Windows"
            else Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
        )
        font = ImageFont.truetype(str(font_path), 21)
        video = args.output / "isaac_dual_franka_cpu.mp4"
        trace = []
        initial = [r.get_joint_positions()[order[:7]].copy() for r, order in zip(robots, indices)]
        start = world.current_time_step_index
        with imageio.get_writer(
            str(video),
            fps=args.fps,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        ) as writer:
            for frame_id in range(args.seconds * args.fps):
                if not app.is_running():
                    raise RuntimeError("Isaac closed before recording finished")
                t = frame_id / args.fps
                targets = []
                for arm, (robot, order) in enumerate(zip(robots, indices)):
                    phase = t * 2 * np.pi / 8
                    q = home.copy()
                    q[0] += (1 if arm == 0 else -1) * 0.32 * np.sin(phase)
                    q[1] += 0.18 * np.sin(phase / 2)
                    q[3] += 0.18 * np.sin(phase)
                    q[5] += 0.15 * np.sin(phase / 2)
                    finger = 0.022 + 0.017 * np.cos(phase)
                    targets.append(q.tolist())
                    robot.apply_action(
                        ArticulationAction(joint_positions=np.r_[q, finger, finger], joint_indices=order)
                    )
                for _ in range(240 // args.fps):
                    world.step(render=False)
                rgb, sensor_time = capture()
                step = int(world.current_time_step_index)
                assert step == start + (frame_id + 1) * (240 // args.fps)
                observed = [r.get_joint_positions()[order[:7]].tolist() for r, order in zip(robots, indices)]
                trace.append(
                    {
                        "frame": frame_id,
                        "physics_step": step,
                        "sim_time": float(world.current_time),
                        "sensor_time": sensor_time,
                        "targets": targets,
                        "qpos": observed,
                    }
                )
                im = Image.fromarray(rgb)
                draw = ImageDraw.Draw(im)
                draw.rectangle((0, 0, args.width, 66), fill=(12, 18, 27))
                draw.text(
                    (20, 9),
                    f"ISAAC SIM 5.1 | DUAL FRANKA | CPU PhysX + RTX | {platform.system()}",
                    fill="white",
                    font=font,
                )
                draw.text(
                    (20, 36),
                    f"sim={world.current_time:.3f}s  step={step}  frame={frame_id + 1}  joint-motion demo",
                    fill=(130, 211, 255),
                    font=font,
                )
                writer.append_data(np.asarray(im))
                if frame_id == args.fps * min(4, args.seconds - 1):
                    im.save(args.output / "cover.png")
                if frame_id % args.fps == 0:
                    print(
                        json.dumps({"recorded_seconds": frame_id // args.fps, "physics_step": step}),
                        flush=True,
                    )
        movement = [
            float(np.max(np.abs(np.array([s["qpos"][i] for s in trace]) - initial[i]))) for i in range(2)
        ]
        if not all(delta > 0.05 for delta in movement):
            raise RuntimeError(f"Both physical articulations must actually move: {movement}")
        (args.output / "trajectory.json").write_text(json.dumps(trace), encoding="utf-8")
        report = {
            "success": True,
            "isaac_version": version,
            "platform": platform.platform(),
            "physics_device": physics.device,
            "gpu_physics": physics.use_gpu_sim,
            "rendering": "Isaac RTX camera",
            "robots": [r.name for r in robots],
            "seconds": args.seconds,
            "fps": args.fps,
            "frames": len(trace),
            "max_joint_motion_rad": movement,
            "remote_rpc_test": False,
            "manipulation_task_success_claimed": False,
            "video_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
        }
        (args.output / "recording.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report), flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
