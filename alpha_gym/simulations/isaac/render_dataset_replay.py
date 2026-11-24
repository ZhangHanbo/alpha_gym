"""Render complete recorded PyBullet trajectories with native Isaac RTX.

The timeline does not advance: link and object poses are restored from data.
This is dataset visualization, not a new Isaac physics rollout or policy test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from .replay_scene import ReplayRenderer


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(args, app):
    import carb
    import cv2
    from PIL import Image, ImageDraw

    manifest = json.loads((args.inputs / "selection.json").read_text(encoding="utf-8"))
    renderer = ReplayRenderer(args.inputs, manifest, args.cache)
    args.output.mkdir(parents=True, exist_ok=True)
    records = manifest["episodes"] if args.episode is None else [manifest["episodes"][args.episode]]
    results = []
    for record in records:
        directory = args.inputs / record["episode_id"]
        if (
            digest(directory / "trajectory.npz") != record["trajectory_sha256"]
            or digest(directory / "link_poses.npz") != record["link_poses_sha256"]
        ):
            raise ValueError("input checksum mismatch")
        with np.load(directory / "trajectory.npz", allow_pickle=False) as data:
            objects = data["object_pose_wxyz"].copy()
            source_steps = data["control_step"].copy()
        with np.load(directory / "link_poses.npz", allow_pickle=False) as loaded:
            links = {k: loaded[k] for k in loaded.files}
        renderer.episode(record)
        count = len(objects) if args.max_frames is None else min(len(objects), args.max_frames)
        output = args.output / record["episode_id"]
        output.mkdir(exist_ok=True)
        renderer.restore(links, objects, 0)
        for _ in range(8):
            warm_images = renderer.capture(validate=False)
        # A new stage may restore renderer defaults during the initial updates.
        renderer.rep.settings.set_render_rtx_realtime(antialiasing="FXAA")
        for _ in range(2):
            warm_images = renderer.capture(validate=False)
        settings = carb.settings.get_settings()
        actual_settings = {
            "shadows": settings.get("/rtx/shadows/enabled"),
            "aa_op": settings.get("/rtx/post/aa/op"),
            "motion_blur": settings.get("/rtx/post/motionblur/enabled"),
        }
        print(json.dumps({"render_settings": actual_settings}), flush=True)
        for name, image in warm_images.items():
            Image.fromarray(image).save(output / f"warm_{name}.png")
        if args.max_frames:
            renderer.stage.GetRootLayer().Export(str((output / "preview_stage.usda").resolve()))
        video = output / "trajectory.mp4"
        command = [
            str(args.ffmpeg),
            "-y",
            "-loglevel",
            "error",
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
        started = time.perf_counter()
        unique = set()
        pose_audits = []
        with (output / "encoder.log").open("w") as log:
            encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
            try:
                with (output / "frames.jsonl").open("w", encoding="utf-8") as trace:
                    for i in range(count):
                        renderer.restore(links, objects, i)
                        images = renderer.capture()
                        if i % 100 == 0 or i in {count // 2, count - 1}:
                            pose_audits.append(renderer.audit_poses(links, objects, i))
                        rgb_hash = hashlib.sha256(images["base_0_rgb"].tobytes()).hexdigest()
                        unique.add(rgb_hash)
                        canvas = Image.new("RGB", (1088, 464), (14, 22, 32))
                        canvas.paste(Image.fromarray(cv2.resize(images["base_0_rgb"], (512, 384))), (0, 80))
                        canvas.paste(Image.fromarray(images["left_wrist_0_rgb"]), (512, 80))
                        canvas.paste(Image.fromarray(images["right_wrist_0_rgb"]), (800, 80))
                        draw = ImageDraw.Draw(canvas)
                        draw.text(
                            (12, 7),
                            f"ISAAC RTX | RECORDED PYBULLET STATES | {record['episode_id']}",
                            fill="white",
                        )
                        draw.text((12, 25), record["program"]["text_en"], fill=(153, 214, 255))
                        draw.text(
                            (12, 43),
                            f"frame {i}/{len(objects) - 1} | source t={i / 20:.2f}s | 20 fps | state replay",
                            fill="white",
                        )
                        for x, label in (
                            (12, "ORIGINAL OVERHEAD"),
                            (524, "LEFT WRIST 145 deg"),
                            (812, "RIGHT WRIST 145 deg"),
                        ):
                            draw.text((x, 63), label, fill=(172, 187, 206))
                        encoder.stdin.write(np.asarray(canvas).tobytes())
                        trace.write(
                            json.dumps(
                                {
                                    "frame": i,
                                    "source_control_step": int(source_steps[i]),
                                    "source_time_s": i / 20,
                                    "rgb_sha256": rgb_hash,
                                }
                            )
                            + "\n"
                        )
                        if i in {0, count // 2, count - 1}:
                            canvas.save(output / f"frame_{i:05d}.png")
                            for name, image in images.items():
                                Image.fromarray(image).save(output / f"{name}_{i:05d}.png")
                        if i % 100 == 0:
                            print(
                                json.dumps(
                                    {
                                        "episode": record["episode_id"],
                                        "frame": i,
                                        "total": count,
                                        "elapsed_s": round(time.perf_counter() - started, 1),
                                    }
                                ),
                                flush=True,
                            )
            finally:
                encoder.stdin.close()
                status = encoder.wait()
            if status:
                raise RuntimeError(f"ffmpeg failed ({status}): {log.name}")
        result = {
            "episode_id": record["episode_id"],
            "frames": count,
            "source_frames": len(objects),
            "full_trajectory": count == len(objects),
            "fps": 20,
            "video_seconds": count / 20,
            "video_sha256": digest(video),
            "unique_overview_frames": len(unique),
            "render_wall_seconds": time.perf_counter() - started,
            "mode": "recorded_state_replay",
            "new_physics_rollout": False,
            "kinematic_validation": record["kinematic_validation"],
            "trajectory_sha256": record["trajectory_sha256"],
            "usd_pose_audit_frames": len(pose_audits),
            "max_usd_world_matrix_or_position_error": max(pose_audits),
            "timeline_time_s": renderer.timeline.get_current_time(),
            "render_settings": actual_settings,
        }
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        results.append(result)
        print(json.dumps({"completed": result}), flush=True)
    (args.output / "render_results.json").write_text(json.dumps(results, indent=2) + "\n")
    renderer.rep.orchestrator.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path.home() / "AppData/Local/alpha-gym/replay-assets")
    parser.add_argument("--ffmpeg", type=Path, default=None)
    parser.add_argument("--episode", type=int)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    if args.ffmpeg is None:
        found = shutil.which("ffmpeg")
        if found is None:
            parser.error("ffmpeg not found; install it on PATH or pass --ffmpeg")
        args.ffmpeg = Path(found)
    from isaacsim import SimulationApp

    saved = sys.argv
    sys.argv = sys.argv[:1]
    app = SimulationApp(
        {
            "headless": True,
            "renderer": "RayTracedLighting",
            "anti_aliasing": 0,
            "multi_gpu": False,
            "limit_cpu_threads": 16,
            "extra_args": ["--/app/vulkan=false"] if os.name == "nt" else [],
        }
    )
    sys.argv = saved
    import carb

    settings = carb.settings.get_settings()
    for prefix in ("/rtx", "/rtx-defaults"):
        settings.set(prefix + "/post/aa/op", 0)
        settings.set(prefix + "/post/motionblur/enabled", False)
        settings.set(prefix + "/shadows/enabled", False)
        settings.set(prefix + "/ecoMode/enabled", False)
    try:
        render(args, app)
    except BaseException:
        traceback.print_exc()
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
