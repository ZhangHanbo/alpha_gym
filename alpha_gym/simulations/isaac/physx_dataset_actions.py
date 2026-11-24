"""Execute Cartesian actions or explicit joint references in CPU PhysX with RTX frames.

Exactly one initial state write is allowed. Cartesian mode uses later states only
for error measurement; joint-reference mode uses recorded joints as motor targets.
Neither mode attaches objects or overwrites later simulated object/robot states.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from .physx_scene import PhysxScene
from .replay_data import sha256 as digest


def run(args):
    import cv2
    from PIL import Image, ImageDraw

    manifest = json.loads((args.inputs / "selection.json").read_text(encoding="utf-8"))
    record = manifest["episodes"][args.episode]
    source = args.inputs / record["episode_id"] / "trajectory.npz"
    if digest(source) != record["trajectory_sha256"]:
        raise ValueError("recorded trajectory checksum mismatch")
    with np.load(source, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    if data["executed_action"].ndim != 2 or data["executed_action"].shape[1] != 14:
        raise ValueError(
            "this legacy Cartesian replay accepts only 14D v1 trajectories; "
            "v2 explicit joint position/velocity commands need a matching actuator adapter"
        )
    count = len(data["executed_action"])
    if args.max_actions is not None:
        count = min(count, args.max_actions)
    # All scene geometry for this episode, without changing the immutable manifest.
    scene_manifest = {**manifest, "episodes": [record]}
    scene = PhysxScene(args.inputs, scene_manifest, args.cache)
    config = scene.setup_physics(record, data)
    output = args.output / record["episode_id"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "physics_configuration.json").write_text(json.dumps(config, indent=2))
    for _ in range(8):
        scene.capture(validate=False)
    scene.rep.settings.set_render_rtx_realtime(antialiasing="FXAA")
    for _ in range(2):
        scene.capture(validate=False)
    scene.stage.GetRootLayer().Export(str(output / "initial_scene.usda"))
    video = output / f"{record['episode_id']}_physx.mp4"
    command = [
        str(args.ffmpeg),
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1088x464",
        "-r",
        "20",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(video),
    ]
    states, reports, motor_targets, render_audits = [], [], [], []
    started = time.perf_counter()
    with (output / "encoder.log").open("w") as enc_log, (output / "frames.jsonl").open("w") as trace:
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=enc_log)
        try:
            for i in range(count + 1):
                if i:
                    if args.control_mode == "joint-reference":
                        state, report, targets = scene.execute_joint_targets(
                            data["arm_qpos"][i].copy(), data["executed_action"][i - 1, [6, 13]]
                        )
                    else:
                        state, report, targets = scene.execute(data["executed_action"][i - 1])
                    reports.append(report)
                    motor_targets.append(targets)
                else:
                    state = scene.snapshot()
                states.append(state)
                images = scene.capture()
                if i % 100 == 0 or i == count:
                    render_audits.append(scene.audit_render_transforms())
                ee_error = np.linalg.norm(
                    state["ee_pose_wxyz"][:, :3] - data["ee_pose_wxyz"][i, :, :3], axis=1
                )
                object_error = np.linalg.norm(
                    state["object_pose_wxyz"][:, :3] - data["object_pose_wxyz"][i, :, :3], axis=1
                )
                canvas = Image.new("RGB", (1088, 464), (14, 22, 32))
                canvas.paste(Image.fromarray(cv2.resize(images["base_0_rgb"], (512, 384))), (0, 80))
                canvas.paste(Image.fromarray(images["left_wrist_0_rgb"]), (512, 80))
                canvas.paste(Image.fromarray(images["right_wrist_0_rgb"]), (800, 80))
                draw = ImageDraw.Draw(canvas)
                draw.text(
                    (12, 7),
                    f"CPU PHYSX + RTX | {args.control_mode.upper()} | {record['episode_id']}",
                    fill="white",
                )
                draw.text((12, 25), record["program"]["text_en"], fill=(153, 214, 255))
                draw.text(
                    (12, 43),
                    f"step {i}/{count} | t={state['simulation_time']:.2f}s | "
                    f"EE error L/R: {ee_error[0]:.3f}/{ee_error[1]:.3f} m | no state correction",
                    fill="white",
                )
                for x, label in ((12, "OVERHEAD"), (524, "LEFT WRIST"), (812, "RIGHT WRIST")):
                    draw.text((x, 63), label, fill=(172, 187, 206))
                encoder.stdin.write(np.asarray(canvas).tobytes())
                trace.write(
                    json.dumps(
                        {
                            "frame": i,
                            "physics_step": int(state["physics_step"]),
                            "simulation_time": float(state["simulation_time"]),
                            "ee_error_m": ee_error.tolist(),
                            "object_error_m": object_error.tolist(),
                            "rgb_sha256": __import__("hashlib")
                            .sha256(images["base_0_rgb"].tobytes())
                            .hexdigest(),
                        }
                    )
                    + "\n"
                )
                if i in {0, min(100, count), count // 2, count}:
                    canvas.save(output / f"frame_{i:05d}.png")
                if i % 100 == 0 or i == count:
                    trace.flush()
                    np.savez_compressed(
                        output / "states_partial.npz",
                        **{k: np.asarray([s[k] for s in states]) for k in state},
                    )
                    print(
                        json.dumps(
                            {
                                "episode": record["episode_id"],
                                "step": i,
                                "total": count,
                                "ee_error_m": ee_error.tolist(),
                                "object_error_max_m": float(object_error.max()),
                                "wall_s": round(time.perf_counter() - started, 1),
                            }
                        ),
                        flush=True,
                    )
        finally:
            encoder.stdin.close()
            status = encoder.wait()
        if status:
            raise RuntimeError(f"encoder failed: {status}")
    arrays = {k: np.asarray([state[k] for state in states]) for k in states[0]}
    arrays.update(
        source_action=data["executed_action"][:count],
        motor_target_qpos=np.asarray(motor_targets),
        source_joint_servo_step=data["joint_servo_step"][:count],
    )
    if args.control_mode == "cartesian-delta":
        arrays["executed_action"] = data["executed_action"][:count]
    else:
        arrays["requested_joint_positions"] = data["arm_qpos"][1 : count + 1]
        arrays["requested_gripper_width"] = data["executed_action"][:count, [6, 13]]
    np.savez_compressed(output / "physx_trajectory.npz", **arrays)
    (output / "ik_reports.json").write_text(json.dumps(reports))
    result = {
        "episode_id": record["episode_id"],
        "mode": "physx_" + args.control_mode.replace("-", "_") + "_rollout",
        "control_mode": args.control_mode,
        "reference_state_used_as_motor_target": args.control_mode == "joint-reference",
        "full_trajectory": count == len(data["executed_action"]),
        "actions": count,
        "frames": count + 1,
        "physics_substeps": int(arrays["physics_step"][-1]),
        "simulation_time_s": float(arrays["simulation_time"][-1]),
        "fps": 20,
        "wall_seconds": time.perf_counter() - started,
        "initial_state_writes": scene.initial_state_writes,
        "later_state_corrections": 0,
        "render_pose_audit_count": len(render_audits),
        "max_render_pose_error_m": max(render_audits),
        "invalid_ik_actions": sum(not all(r["valid"] for r in rs) for rs in reports),
        "source_joint_servo_actions": int(data["joint_servo_step"][:count].sum()),
        "source_trajectory_sha256": digest(source),
        "video_sha256": digest(video),
        "trajectory_sha256": digest(output / "physx_trajectory.npz"),
        "physics": config,
    }
    (output / "result.json").write_text(json.dumps(result, indent=2))
    scene.rep.orchestrator.stop()
    scene.world.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--max-actions", type=int)
    parser.add_argument(
        "--control-mode",
        choices=("cartesian-delta", "joint-reference"),
        default="cartesian-delta",
        help="joint-reference uses recorded joints as drive targets; it is not original-action replay",
    )
    parser.add_argument("--cache", type=Path, default=Path.home() / "AppData/Local/alpha-gym/replay-assets")
    parser.add_argument("--ffmpeg", type=Path, default=None)
    args = parser.parse_args()
    if args.ffmpeg is None:
        found = shutil.which("ffmpeg")
        if found is None:
            parser.error("ffmpeg not found; install it on PATH or pass --ffmpeg")
        args.ffmpeg = Path(found)
    from isaacsim import SimulationApp

    saved, sys.argv = sys.argv, sys.argv[:1]
    app = SimulationApp(
        {
            "headless": True,
            "renderer": "RayTracedLighting",
            "multi_gpu": False,
            "limit_cpu_threads": 16,
            "extra_args": ["--/app/vulkan=false"] if os.name == "nt" else [],
        }
    )
    sys.argv = saved
    import carb

    for prefix in ("/rtx", "/rtx-defaults"):
        for key in ("/post/motionblur/enabled", "/shadows/enabled", "/ecoMode/enabled"):
            carb.settings.get_settings().set(prefix + key, False)
    try:
        run(args)
    except BaseException:
        traceback.print_exc()
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
