"""Validate a real Isaac service from the client and optionally record received RGB."""

import argparse
import hashlib
import json
import platform
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import grpc
import numpy as np

from alpha_gym.remote import Client
from alpha_gym.remote import remote_sim_pb2 as pb
from alpha_gym.remote.codec import encode_tensor

from .contract import CAMERA, CONTRACT, DUAL_CONTRACT, DUAL_SCENE, ISAAC_VERSION, SCENE, SUBSTEPS


def run(endpoint: str, output: Path, steps: int, *, record_video: bool = False) -> dict:
    evidence: dict = {
        "passed": False,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "client_platform": platform.platform(),
        "steps": steps,
    }
    output.mkdir(parents=True, exist_ok=True)
    try:
        with Client(endpoint, timeout=120) as client:
            desc = client.descriptor
            if desc["backend"] != "isaacsim" or desc["scene"] not in (SCENE, DUAL_SCENE):
                raise RuntimeError("probe requires the real Isaac Franka diagnostic service")
            if desc["versions"].get("isaacsim", "").split(".")[:3] != ISAAC_VERSION.split("."):
                raise RuntimeError("probe requires a verified Isaac 5.1 installation, not an engine double")
            if steps > desc["horizon"]:
                raise ValueError("probe steps exceed server horizon")
            contract = DUAL_CONTRACT if desc["scene"] == DUAL_SCENE else CONTRACT
            names = tuple(desc["robot_names"])
            evidence.update(
                server_versions=desc["versions"],
                boot_id=client.boot_id,
                scene=desc["scene"],
                robot_names=names,
            )
            first = client.reset(seed=7)
            repeated = client.reset(seed=7)
            np.testing.assert_allclose(
                first["entities"]["cube"].fields["pose_wxyz"],
                repeated["entities"]["cube"].fields["pose_wxyz"],
                atol=1e-6,
                rtol=0,
            )
            for name in names:
                np.testing.assert_allclose(
                    first["robots"][name].fields["qpos"],
                    repeated["robots"][name].fields["qpos"],
                    atol=1e-6,
                    rtol=0,
                )
            changed = client.reset(seed=11)
            if np.allclose(
                changed["entities"]["cube"].fields["pose_wxyz"], first["entities"]["cube"].fields["pose_wxyz"]
            ):
                raise RuntimeError("changing seed did not change initial cube position")
            initial = client.reset(seed=0)
            initial_physics = client.physics_step
            q0 = {n: initial["robots"][n].fields["qpos"].copy() for n in names}
            width0 = {n: initial["robots"][n].fields["gripper_width_m"] for n in names}
            height0 = initial["entities"]["cube"].fields["pose_wxyz"][2]
            before = (client.control_step, client.physics_step, client.sim_time)
            time.sleep(1)  # Exercise the main-thread Kit idle hook.
            image = client.render(CAMERA).fields
            if before != (client.control_step, client.physics_step, client.sim_time):
                raise RuntimeError("idle or render advanced physics")
            hashes = {hashlib.sha256(image["rgb"].tobytes()).hexdigest()}
            latencies, cycle_latencies = [], []
            joint_motion = dict.fromkeys(names, 0.0)
            gripper_motion = dict.fromkeys(names, 0.0)
            video = output / "isaac_remote_franka.mp4"
            if record_video:
                import imageio.v2 as imageio
                from PIL import Image, ImageDraw

                writer = imageio.get_writer(
                    str(video),
                    fps=1 / desc["control_dt"],
                    codec="libx264",
                    quality=8,
                    macro_block_size=1,
                    ffmpeg_params=["-movflags", "+faststart"],
                )
            else:
                writer = nullcontext()
            with writer as recording, (output / "trace.jsonl").open("w") as trace:
                for i in range(steps):
                    action = np.array(desc["action"]["home"], copy=True).reshape(len(names), 8)
                    for arm in range(len(names)):
                        if record_video:
                            phase = (i + 1) * desc["control_dt"] * 2 * np.pi / 8
                            action[arm, 0] += (-1 if arm else 1) * 0.32 * np.sin(phase)
                            action[arm, 1] += 0.18 * np.sin(phase / 2)
                            action[arm, 3] += 0.18 * np.sin(phase)
                            action[arm, 5] += 0.15 * np.sin(phase / 2)
                            action[arm, 7] = 0.044 + 0.034 * np.cos(phase)
                        else:
                            action[arm, 0] += (-1 if arm else 1) * 0.15 * (i + 1) / steps
                            action[arm, 7] = 0.08 - 0.04 * (i + 1) / steps
                    action = action.reshape(-1)
                    started = time.perf_counter()
                    payload = client.step(action, contract=contract, frame="joint")
                    latencies.append(1000 * (time.perf_counter() - started))
                    if i == 0:
                        # A stale duplicate must not execute the same action a second time.
                        try:
                            client.stub.Step(
                                pb.StepRequest(
                                    boot_id=client.boot_id,
                                    episode_id=client.episode_id,
                                    expected_step=0,
                                    command=pb.Action(
                                        values=encode_tensor(action), contract=contract, frame="joint"
                                    ),
                                ),
                                timeout=10,
                            )
                        except grpc.RpcError as exc:
                            if (
                                exc.code() != grpc.StatusCode.FAILED_PRECONDITION
                                or "STEP_CONFLICT" not in exc.details()
                            ):
                                raise
                        else:
                            raise RuntimeError("duplicate Step unexpectedly accepted")
                        evidence["duplicate_step_rejected"] = True
                    image = client.render(CAMERA).fields
                    cycle_latencies.append(1000 * (time.perf_counter() - started))
                    if image["physics_step"] != initial_physics + (i + 1) * SUBSTEPS:
                        raise RuntimeError("frame step does not match the actual physics steps")
                    if not np.any(image["depth_m"] > 0) or np.std(image["rgb"]) < 1:
                        raise RuntimeError("invalid depth or blank RGB image")
                    digest = hashlib.sha256(image["rgb"].tobytes()).hexdigest()
                    hashes.add(digest)
                    observed = {n: payload["robots"][n].fields["qpos"].tolist() for n in names}
                    for name in names:
                        robot = payload["robots"][name].fields
                        joint_motion[name] = max(
                            joint_motion[name], float(np.max(np.abs(robot["qpos"] - q0[name])))
                        )
                        gripper_motion[name] = max(
                            gripper_motion[name], abs(float(robot["gripper_width_m"]) - width0[name])
                        )
                    trace.write(
                        json.dumps(
                            {
                                "control_step": client.control_step,
                                "physics_step": client.physics_step,
                                "sim_time": client.sim_time,
                                "qpos": observed,
                                "action": action.tolist(),
                                "rgb_sha256": digest,
                                "step_rpc_ms": latencies[-1],
                                "step_render_ms": cycle_latencies[-1],
                            }
                        )
                        + "\n"
                    )
                    if record_video:
                        # All pixels originate in Isaac; only these two status lines are client overlays.
                        frame = Image.fromarray(image["rgb"])
                        draw = ImageDraw.Draw(frame)
                        draw.rectangle((0, 0, frame.width, 42), fill=(12, 18, 27))
                        draw.text(
                            (12, 6),
                            f"ISAAC 5.1 | {len(names)} FRANKA | CPU PhysX + RTX | Windows -> WSL gRPC",
                            fill="white",
                        )
                        draw.text(
                            (12, 24),
                            f"control={client.control_step} physics={client.physics_step} "
                            f"sim={client.sim_time:.3f}s",
                            fill=(130, 211, 255),
                        )
                        recording.append_data(np.asarray(frame))
                        if i in (0, steps // 2, steps - 1):
                            frame.save(output / f"frame_{i:04d}.png")
                    if i % 40 == 0:
                        print(json.dumps({"progress": i + 1, "steps": steps}), flush=True)
            cube_fall = float(height0 - payload["entities"]["cube"].fields["pose_wxyz"][2])
            if (
                min(joint_motion.values()) < 0.02
                or min(gripper_motion.values()) < 0.01
                or cube_fall < 0.05
                or len(hashes) < 3
            ):
                raise RuntimeError("insufficient measured robot/gripper/cube/image change")
            np.savez_compressed(output / "last_rgbd.npz", **image)
            evidence.update(
                physics_validated=True,
                rgbd_validated=True,
                max_joint_motion_rad=joint_motion,
                gripper_motion_m=gripper_motion,
                cube_fall_m=cube_fall,
                unique_rgb_frames=len(hashes),
                initial_physics_step=initial_physics,
                final_physics_step=client.physics_step,
                step_rpc_ms_p50=float(np.percentile(latencies, 50)),
                step_rpc_ms_p95=float(np.percentile(latencies, 95)),
                step_render_ms_p50=float(np.percentile(cycle_latencies, 50)),
                step_render_ms_p95=float(np.percentile(cycle_latencies, 95)),
                contacts_validated=False,
                behavior_task_validated=False,
                seed_reset_validated=True,
                idle_render_clock_validated=True,
            )
            if record_video:
                evidence["video"] = {
                    "path": str(video),
                    "frames": steps,
                    "fps": 1 / desc["control_dt"],
                    "seconds": steps * desc["control_dt"],
                    "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
                }
        evidence.update(passed=True, close_rpc_completed=True)
    except Exception as exc:
        evidence.update(passed=False, error=f"{type(exc).__name__}: {exc}")
    evidence["completed_at"] = datetime.now(timezone.utc).isoformat()
    (output / "probe.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="127.0.0.1:50051")
    parser.add_argument("--output", type=Path, default=Path("artifacts/isaac_franka_probe"))
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--record-video", action="store_true")
    args = parser.parse_args()
    if args.steps < 8:
        parser.error("at least 8 steps required")
    result = run(args.endpoint, args.output, args.steps, record_video=args.record_video)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
