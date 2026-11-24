"""Record only RGB-D returned over TCP; no local world or expert access.

Run from the repository root with the pybullet, remote and video extras installed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from alpha_gym.remote import connect
from alpha_gym.remote.pybullet_server import FLEXIV, FRANKA
from alpha_gym.simulations.pybullet.action import hold_action
from alpha_gym.simulations.pybullet.flexiv_umi_action import hold_umi_action, quat_wxyz_to_matrix
from alpha_gym.simulations.runtime_v2 import ActionCommand
from alpha_gym.video_artifacts import probe_video, write_review_sheet


@lru_cache(maxsize=16)
def font(size):
    for filename in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ):
        if Path(filename).exists():
            return ImageFont.truetype(filename, size)
    return ImageFont.load_default(size=size)


def compose(frame, *, label, endpoint, pid, step, total, sim_time, latency_ms, states):
    canvas = Image.new("RGB", (1280, 800), "#0c1422")
    draw = ImageDraw.Draw(canvas)
    draw.text((28, 18), "ALPHA GYM  /  REMOTE SIMULATION", font=font(26), fill="#f1f5f9")
    draw.text(
        (28, 56), f"{label}   |   Real PyBullet server + local Python client", font=font(18), fill="#7dd3fc"
    )
    canvas.paste(Image.fromarray(frame.rgb).resize((896, 672), Image.Resampling.LANCZOS), (16, 94))
    draw.rectangle((930, 94, 1264, 766), fill="#142237")
    draw.text((948, 110), "LIVE RPC EVIDENCE", font=font(19), fill="#6ee7b7")
    details = [
        f"TCP {endpoint}",
        f"Server PID {pid}",
        f"Client PID {os.getpid()}",
        f"Control step  {step:03d} / {total}",
        f"Physics step  {frame.physics_step}",
        f"Sim clock     {sim_time:.3f} s",
        f"Step RPC      {latency_ms:.1f} ms",
        "Frame step = action result step",
    ]
    for index, line in enumerate(details):
        draw.text((948, 145 + index * 28), line, font=font(16), fill="#dbeafe")
    depth = frame.depth_m
    valid = depth > 0
    lo, hi = np.percentile(depth[valid], [5, 95])
    normal = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = np.stack((1 - normal, 0.25 + 0.65 * (1 - normal), normal), axis=-1)
    rgb[~valid] = 0
    canvas.paste(Image.fromarray((rgb * 255).astype(np.uint8)).resize((304, 228)), (946, 418))
    draw.text((948, 387), "DEPTH  /  metric float32", font=font(17), fill="#7dd3fc")
    for i, (name, state) in enumerate(states.items()):
        x, y, z = state.ee_pose_wxyz[:3]
        draw.text(
            (948, 670 + i * 28), f"{name:5s} xyz {x:+.2f} {y:+.2f} {z:+.2f}", font=font(14), fill="#dbeafe"
        )
    draw.text(
        (28, 776),
        "Synchronous control + RGB-D over gRPC | Motion demo, not task-success evaluation",
        font=font(14),
        fill="#94a3b8",
    )
    return np.asarray(canvas)


def command_for(task, remote, initial, index, steps):
    """Small Cartesian motion from public state only; no privileged simulator access."""
    # A one-way reach stays clear of the tabletop on the Flexiv diagnostic path.
    phase = math.pi * index / max(steps - 1, 1)
    base = hold_action() if task == FRANKA else hold_umi_action()
    values = base.values.copy()
    names = ("left", "right") if task == FRANKA else ("right", "left")
    for arm, name in enumerate(names):
        current = remote.robot_state(name).ee_pose_wxyz
        side = -1 if initial[name][0] < 0 else 1
        offset = np.array(
            [
                side * 0.04 * (1 - math.cos(phase)),
                0.05 * math.sin(phase) * (-1 if arm else 1),
                0.055 * (1 - math.cos(phase)),
            ]
        )
        delta = initial[name][:3] + offset - current[:3]
        if task == FLEXIV:
            delta = quat_wxyz_to_matrix(current[3:]).T @ delta
        start = arm * (7 if task == FRANKA else 10)
        values[start : start + 3] = np.clip(delta, -0.005, 0.005)
        values[start + (6 if task == FRANKA else 9)] = (
            0.055 + 0.025 * math.cos(phase) if task == FRANKA else 0.5 + 0.45 * math.cos(phase)
        )
    return ActionCommand(values, base.contract, base.frame)


def run(output, steps):
    output.mkdir(parents=True, exist_ok=True)
    video = output / "remote_pybullet_demo.mp4"
    runs = []
    started = datetime.now(timezone.utc).isoformat()
    with imageio.get_writer(
        video, fps=20, codec="libx264", quality=8, ffmpeg_params=["-movflags", "+faststart"]
    ) as writer:
        for task, label in ((FRANKA, "DUAL FRANKA"), (FLEXIV, "DUAL FLEXIV")):
            name = "franka" if task == FRANKA else "flexiv"
            ready = output / f"{name}_ready.json"
            ready.unlink(missing_ok=True)
            args = [
                sys.executable,
                "-m",
                "alpha_gym.remote.pybullet_server",
                "--port",
                "0",
                "--task",
                task,
                "--horizon",
                str(steps),
                "--ready-file",
                str(ready),
            ]
            with (output / f"{name}_server.log").open("w") as log:
                process = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
                try:
                    deadline = time.monotonic() + 60
                    while not ready.exists():
                        if process.poll() is not None or time.monotonic() > deadline:
                            raise RuntimeError(f"server did not start; inspect {log.name}")
                        time.sleep(0.05)
                    connection = json.loads(ready.read_text())
                    assert process.pid == connection["pid"] != os.getpid()
                    with connect(connection["endpoint"]) as remote:
                        remote.reset(seed=0)
                        initial = {
                            name: remote.robot_state(name).ee_pose_wxyz.copy() for name in remote.robot_names
                        }
                        movement = {name: 0.0 for name in remote.robot_names}
                        latencies = []
                        with (output / f"{name}_trace.jsonl").open("w") as trace:
                            for index in range(steps):
                                command = command_for(task, remote, initial, index, steps)
                                before = time.perf_counter()
                                result = remote.step(command)
                                latency_ms = (time.perf_counter() - before) * 1000
                                latencies.append(latency_ms)
                                frame = remote.render()
                                assert frame.control_step == remote.client.control_step == index + 1
                                assert frame.physics_step == remote.client.physics_step
                                assert result.truncated == (index == steps - 1)
                                assert frame.depth_m is not None and np.isfinite(frame.depth_m).all()
                                states = {name: remote.robot_state(name) for name in remote.robot_names}
                                for arm, state in states.items():
                                    movement[arm] = max(
                                        movement[arm],
                                        float(np.linalg.norm(state.ee_pose_wxyz[:3] - initial[arm][:3])),
                                    )
                                writer.append_data(
                                    compose(
                                        frame,
                                        label=label,
                                        endpoint=connection["endpoint"],
                                        pid=process.pid,
                                        step=index + 1,
                                        total=steps,
                                        sim_time=remote.client.sim_time,
                                        latency_ms=latency_ms,
                                        states=states,
                                    )
                                )
                                trace.write(
                                    json.dumps(
                                        {
                                            "episode_id": remote.client.episode_id,
                                            "control_step": frame.control_step,
                                            "physics_step": frame.physics_step,
                                            "sim_time": remote.client.sim_time,
                                            "action": command.values.tolist(),
                                            "contract": command.contract,
                                            "ee_poses": {
                                                k: v.ee_pose_wxyz.tolist() for k, v in states.items()
                                            },
                                            "rgb_sha256": hashlib.sha256(frame.rgb.tobytes()).hexdigest(),
                                            "depth_sha256": hashlib.sha256(
                                                frame.depth_m.tobytes()
                                            ).hexdigest(),
                                            "step_rpc_ms": latency_ms,
                                            "terminated": result.terminated,
                                            "truncated": result.truncated,
                                        }
                                    )
                                    + "\n"
                                )
                                if (index + 1) % 40 == 0:
                                    print(
                                        f"{label}: {index + 1}/{steps} frames, movement={movement}",
                                        flush=True,
                                    )
                        assert all(0.02 < value < 0.20 for value in movement.values()), movement
                        runs.append(
                            {
                                "task": task,
                                "descriptor": remote.client.descriptor,
                                "steps": steps,
                                "seed": 0,
                                "boot_id": remote.client.boot_id,
                                "episode_id": remote.client.episode_id,
                                "server_pid": process.pid,
                                "client_pid": os.getpid(),
                                "endpoint": connection["endpoint"],
                                "server_command": args,
                                "max_ee_displacement_m": movement,
                                "step_rpc_ms": {
                                    "p50": float(np.percentile(latencies, 50)),
                                    "p95": float(np.percentile(latencies, 95)),
                                },
                                "rgb_shape": list(frame.rgb.shape),
                                "depth_shape": list(frame.depth_m.shape),
                                "final_truncated": result.truncated,
                            }
                        )
                    assert process.wait(timeout=10) == 0
                finally:
                    if process.poll() is None:
                        process.terminate()
                        process.wait(timeout=10)
    metadata = probe_video(video)
    assert metadata["frames"] == steps * 2
    sheet = output / "remote_pybullet_demo_review.png"
    write_review_sheet(video, sheet)
    report = {
        "schema": "alpha_gym.remote.pybullet.demo.v1",
        "passed": True,
        "started_at": started,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "transport": "gRPC over loopback TCP, separate server processes",
        "scope": "communication and physical motion; not manipulation task success",
        "runs": runs,
        "video": {"path": str(video), **metadata, "sha256": hashlib.sha256(video.read_bytes()).hexdigest()},
    }
    (output / "demo_run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"passed": True, "video": str(video), **metadata}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/remote_pybullet_20260925"))
    parser.add_argument("--steps", type=int, default=240)
    options = parser.parse_args()
    run(options.output, options.steps)
