"""Record a deterministic random-action episode from native MobilePush over RemoteSim."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np

from alpha_gym.remote import Client

AMPLITUDES = {
    "Joint_Ground_Vehicle_X": 0.27,
    "Joint_Ground_Vehicle_Y": 0.22,
    "Joint_Ground_Vehicle_Z": 0.20,
    "Joint_Left_Shoulder_Outer": 0.22,
    "Joint_Right_Shoulder_Outer": 0.22,
    "Joint_Left_Elbow": 0.30,
    "Joint_Right_Elbow": 0.30,
}
CONTROL_TICKS = 180
FRAME_STRIDE = 2


def record(client: Client, instance: str, archive_sha256: str, seed: int, output: Path) -> dict:
    spec = client.descriptor
    action_spec = spec["action"]
    if (
        spec.get("backend") != "isaacsim"
        or spec.get("scene") != "mobile.mobile_push_v1"
        or spec.get("instance_id") != instance
        or spec.get("archive_sha256") != archive_sha256
        or action_spec["contract"] != "autolife_joint_position_velocity_v1"
        or action_spec["frame"] != "joint"
        or action_spec["dim"] != 72
        or "topdown_rgb" not in spec["cameras"]
        or spec["horizon"] <= CONTROL_TICKS
    ):
        raise ValueError("Expected the requested native MobilePush episode with topdown_rgb and horizon >180")

    names = spec["joint_names"]["autolife"]
    joints = [names.index(name) for name in AMPLITUDES]
    obs = client.reset(seed=0)["observation"]
    if obs["reset_audit"]["status"] != "reset_state_verified" or obs["physics_step"] != 0:
        raise RuntimeError("Expected a verified zero-step reset")

    hold = np.asarray(obs["executed_action"], dtype=np.float64).copy()
    limits = np.asarray(obs["action_limits"]["position"])[joints]
    hold[36:] = 0
    targets = np.random.default_rng(seed).uniform(-1, 1, (7, len(joints))) * list(AMPLITUDES.values())
    targets[0] = 0
    commands, measured = [], []
    camera = spec["cameras"]["topdown_rgb"]
    height, width = camera["height"], camera["width"]
    with (output / "frames.rgb").open("xb") as frames:
        for tick in range(1, CONTROL_TICKS + 1):
            segment, phase = divmod(tick - 1, 30)
            progress = (phase + 1) / 30
            blend = progress**2 * (3 - 2 * progress)
            action = hold.copy()
            requested = hold[joints] + (1 - blend) * targets[segment] + blend * targets[segment + 1]
            action[joints] = np.clip(requested, limits[:, 0], limits[:, 1])
            reply = client.step(action, contract=action_spec["contract"], frame=action_spec["frame"])
            result = reply["result"].fields
            if result["terminated"] or result["truncated"]:
                raise RuntimeError("Unexpected episode end")
            obs = result["observation"]
            commands.append(action)
            measured.append(obs["qpos"])
            if tick % FRAME_STRIDE == 0:
                frame = client.render("topdown_rgb").fields
                rgb = np.asarray(frame["rgb"])
                if rgb.shape != (height, width, 3) or rgb.dtype != np.uint8 or np.ptp(rgb) == 0:
                    raise RuntimeError("Invalid or uniform RGB frame")
                if frame["control_step"] != tick or frame["extrinsics_world_from_camera"][2, 2] > -0.999:
                    raise RuntimeError("Expected synchronized overhead camera frame")
                frames.write(rgb.tobytes())

    expected_physics_steps = CONTROL_TICKS * spec["substeps_per_control"]
    if client.physics_step != expected_physics_steps or not math.isclose(
        obs["sim_time_s"], CONTROL_TICKS * spec["control_dt"], abs_tol=1e-4
    ):
        raise RuntimeError("Unexpected physics clock at the end of recording")
    joint_range = float(np.ptp(measured, axis=0).max())
    if joint_range <= 0.05:
        raise RuntimeError("Measured robot motion was too small")
    np.savez(output / "control-trace.npz", commands=commands, measured_positions=measured)
    return {
        "instance": instance,
        "archive_sha256": archive_sha256,
        "seed": seed,
        "controls": CONTROL_TICKS,
        "physics_steps": client.physics_step,
        "simulation_seconds": obs["sim_time_s"],
        "frames": CONTROL_TICKS // FRAME_STRIDE,
        "fps": 1 / (FRAME_STRIDE * spec["control_dt"]),
        "width": width,
        "height": height,
        "max_measured_joint_range": joint_range,
    }


def encode_recording(output: Path, report: dict, ffmpeg: str) -> None:
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{report['width']}x{report['height']}",
            "-framerate",
            str(report["fps"]),
            "-i",
            str(output / "frames.rgb"),
            "-c:v",
            "libx264",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output / "mobilepush-topdown-random.mp4"),
        ],
        check=True,
    )
    (output / "frames.rgb").unlink()
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="127.0.0.1:50051")
    parser.add_argument("--instance", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        parser.error("ffmpeg must be on PATH")
    archive_sha256 = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    with Client(args.endpoint, timeout=180) as client:
        report = record(client, args.instance, archive_sha256, args.seed, args.output)
    encode_recording(args.output, report, ffmpeg)


if __name__ == "__main__":
    main()
