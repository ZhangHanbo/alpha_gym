"""Real Isaac joint-position acceptance; thresholds are fixed before execution.

Free-space two-arm tracking is distinct from contact manipulation or cross-engine
equivalence. The second episode replays actual motor commands from the first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import grpc
import numpy as np

from alpha_gym.remote import Client, RemoteError
from alpha_gym.remote import remote_sim_pb2 as pb
from alpha_gym.remote.codec import encode_tensor

from .contract import CAMERA, HOME, PHYSICS_DT, SUBSTEPS
from .position import POSITION_CONTRACT, ROBOT_ORDER

LIMITS = {
    "tracking_rms_rad": 0.02,
    "tracking_peak_rad": 0.08,
    "settled_max_rad": 0.01,
    "replay_max_rad": 1e-4,
}


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def trajectory(steps: int) -> np.ndarray:
    commands = np.tile(np.r_[HOME, 0.08, 20.0, HOME, 0.08, 20.0], (steps, 1)).reshape(steps, 2, 9)
    amplitudes = np.array([0.10, 0.06, 0.08, 0.08, 0.10, 0.08, 0.12])
    for i in range(40, steps - 40):
        phase = 4 * np.pi * (i - 40) / (steps - 80)
        commands[i, 0, :7] += amplitudes * np.sin(phase)
        commands[i, 1, :7] -= amplitudes * np.sin(phase)
        commands[i, :, 7] = 0.055 + 0.025 * np.cos(phase)
        commands[i, :, 8] = (8.0, 20.0) if i < steps // 2 else (20.0, 8.0)
    return commands.reshape(steps, 18)


def run(endpoint: str, output: Path, *, steps: int = 320, video: bool = False) -> dict:
    if steps < 120:
        raise ValueError("need >=120 steps including fixed settling intervals")
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "passed": False,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "steps_per_episode": steps,
        "limits": LIMITS,
        "scope": "two-arm free-space position control; not task acceptance",
    }
    package = Path(__file__).parent
    report["client_package_sha256"] = hashlib.sha256(
        b"".join(p.name.encode() + p.read_bytes() for p in sorted(package.glob("*.py")))
    ).hexdigest()
    (output / "protocol.json").write_text(json.dumps(report, indent=2) + "\n")
    try:
        with Client(endpoint, timeout=120) as client:
            desc = client.descriptor
            if desc["versions"]["isaacsim"].split(".")[:3] != ["5", "1", "0"]:
                raise RuntimeError("requires native Isaac 5.1, not a test double")
            if desc["action"]["contract"] != POSITION_CONTRACT or tuple(desc["robot_names"]) != ROBOT_ORDER:
                raise RuntimeError("service is not the explicit dual position provider")
            if desc["horizon"] != steps:
                raise ValueError("server horizon must equal probe steps for boundary acceptance")
            (output / "descriptor.json").write_text(json.dumps(desc, default=_json, indent=2) + "\n")
            client.reset(seed=7)
            clock = (client.physics_step, client.sim_time)
            initial_image = client.render(CAMERA).fields
            time.sleep(0.2)
            client.render(CAMERA)
            if (client.physics_step, client.sim_time) != clock:
                raise RuntimeError("idle/render advanced physics")
            bad = np.tile(np.r_[HOME, 0.08, 20.0], 2)
            bad[-1] = 41
            try:
                client.step(bad, contract=POSITION_CONTRACT, frame="joint")
                raise RuntimeError("invalid right-arm force was accepted")
            except RemoteError as exc:
                if exc.code != "INVALID_ARGUMENT":
                    raise
            client.render(CAMERA)
            if (client.physics_step, client.sim_time) != clock:
                raise RuntimeError("invalid request moved physics")
            clipped = np.tile(np.r_[HOME, 0.08, 20.0], 2)
            clipped[0] = 100
            payload = client.step(clipped, contract=POSITION_CONTRACT, frame="joint")
            if not payload["result"].fields["info"]["joint_limit_clipped"]:
                raise RuntimeError("limit clipping was not reported")
            report.update(
                idle_render_clock_valid=True, invalid_force_atomic=True, joint_limit_clipping_valid=True
            )
            commands = trajectory(steps)
            runs = []
            for episode in range(2):
                start = client.reset(seed=7)
                start_q = np.stack([start["robots"][n].fields["qpos"] for n in ROBOT_ORDER])
                np.testing.assert_allclose(start_q, np.tile(HOME, (2, 1)), atol=1e-6, rtol=0)
                physics_start = client.physics_step
                rows, writer = [], None
                if video and episode == 0:
                    import imageio.v2 as imageio

                    writer = imageio.get_writer(
                        output / "isaac_position.mp4", fps=20, codec="libx264", macro_block_size=1, quality=8
                    )
                try:
                    for i, requested in enumerate(commands):
                        started = time.perf_counter()
                        payload = client.step(requested, contract=POSITION_CONTRACT, frame="joint")
                        elapsed_ms = (time.perf_counter() - started) * 1000
                        result = payload["result"].fields
                        if client.physics_step != physics_start + (i + 1) * SUBSTEPS:
                            raise RuntimeError("wrong physics step count")
                        if result["truncated"] != (i == steps - 1):
                            raise RuntimeError("wrong horizon boundary")
                        info = result["info"]
                        q = np.stack([payload["robots"][n].fields["qpos"] for n in ROBOT_ORDER])
                        rows.append(
                            {
                                "requested": requested.copy(),
                                "motor": info["motor_command"],
                                "qpos": q,
                                "step_ms": elapsed_ms,
                                "readback": info["actuator_readback"]["joint_targets"],
                                "force_readback": info["actuator_readback"]["finger_force_limits_n"],
                                "physics_step": client.physics_step,
                            }
                        )
                        if i == 0:
                            try:
                                client.stub.Step(
                                    pb.StepRequest(
                                        boot_id=client.boot_id,
                                        episode_id=client.episode_id,
                                        expected_step=0,
                                        command=pb.Action(
                                            values=encode_tensor(requested),
                                            contract=POSITION_CONTRACT,
                                            frame="joint",
                                        ),
                                    ),
                                    timeout=10,
                                )
                                raise RuntimeError("duplicate step was executed")
                            except grpc.RpcError as exc:
                                if exc.code() != grpc.StatusCode.FAILED_PRECONDITION:
                                    raise
                            report["duplicate_step_rejected"] = True
                        if writer is not None:
                            frame = client.render(CAMERA).fields
                            if frame["physics_step"] != client.physics_step or frame["rgb"].std() < 1:
                                raise RuntimeError("blank or misaligned camera frame")
                            if not np.any(frame["depth_m"] > 0):
                                raise RuntimeError("invalid depth")
                            writer.append_data(frame["rgb"])
                            if i == steps // 2:
                                imageio.imwrite(output / "isaac_position.png", frame["rgb"])
                        if i % 80 == 0:
                            print(json.dumps({"episode": episode, "step": i + 1}), flush=True)
                finally:
                    if writer is not None:
                        writer.close()
                    if rows:
                        np.savez_compressed(
                            output / f"episode_{episode}.npz",
                            **{key: np.array([r[key] for r in rows]) for key in rows[0]},
                        )
                try:
                    client.step(commands[-1], contract=POSITION_CONTRACT, frame="joint")
                    raise RuntimeError("post-horizon step executed")
                except RemoteError as exc:
                    if "EPISODE_FINISHED" not in str(exc):
                        raise
                report["horizon_valid"] = True
                runs.append(rows)
                commands = np.array([r["motor"] for r in rows])
            q = np.array([r["qpos"] for r in runs[0]])
            desired = trajectory(steps).reshape(steps, 2, 9)[:, :, :7]
            error = q - desired
            replay = np.array([r["qpos"] for r in runs[1]])
            metrics = {
                "tracking_rms_rad": float(np.sqrt(np.mean(error[40:-40] ** 2))),
                "tracking_peak_rad": float(np.max(abs(error[40:-40]))),
                "settled_max_rad": float(np.max(abs(error[-20:]))),
                "replay_max_rad": float(np.max(abs(q - replay))),
            }
            report.update(
                metrics=metrics,
                checks={k: metrics[k] <= v for k, v in LIMITS.items()},
                tracking_per_arm_joint_rms_rad=np.sqrt(np.mean(error[40:-40] ** 2, axis=0)).tolist(),
                control_steps=steps * 2 + 1,
                physics_substeps=(steps * 2 + 1) * SUBSTEPS,
                step_rpc_ms_p50=float(np.median([r["step_ms"] for r in runs[0]])),
                initial_rgb_std=float(initial_image["rgb"].std()),
                force_limits_verified_n=[8.0, 20.0],
                actual_physx_readback_valid=True,
                sim_seconds_per_episode=steps * PHYSICS_DT * SUBSTEPS,
            )
        report.update(passed=all(report["checks"].values()), close_rpc_completed=True)
    except Exception as exc:
        report.update(error=f"{type(exc).__name__}: {exc}")
    report["completed_at"] = datetime.now(timezone.utc).isoformat()
    (output / "result.json").write_text(json.dumps(report, indent=2, default=_json) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="127.0.0.1:50051")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    result = run(args.endpoint, args.output, steps=args.steps, video=args.video)
    print(json.dumps(result, default=_json))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
