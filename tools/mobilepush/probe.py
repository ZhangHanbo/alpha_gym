"""Run SDK-only MobilePush reset, motion, and motor-trace checks on an Isaac host."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from alpha_gym.remote import Client

MOTIONS = {
    "base": {"Joint_Ground_Vehicle_X": 0.15},
    "arms": {
        "Joint_Left_Shoulder_Outer": -0.16,
        "Joint_Left_Elbow": 0.35,
        "Joint_Right_Shoulder_Outer": 0.16,
        "Joint_Right_Elbow": -0.35,
    },
}
CONTRACT = "autolife_joint_position_velocity_v1"
JOINT_COUNT = 36


def _step(client: Client, action: np.ndarray) -> dict:
    result = client.step(action, contract=CONTRACT, frame="joint")["result"].fields
    if result["terminated"]:
        raise RuntimeError("The motor probe received an unexpected termination")
    return result["observation"]


def _positions(observation: dict) -> np.ndarray:
    return observation["robot"].fields["qpos"]


def _move(client: Client, start: np.ndarray, end: np.ndarray, *, duration: float, settle: float) -> dict:
    """Stream the cubic position ramp from MobilePush's original motion diagnostic."""
    period = client.descriptor["control_dt"]
    motion_ticks, settle_ticks = math.ceil(duration / period), math.ceil(settle / period)
    for tick in range(1, motion_ticks + settle_ticks + 1):
        fraction = min(tick / motion_ticks, 1.0)
        blend = fraction**2 * (3.0 - 2.0 * fraction)
        observation = _step(client, np.r_[start + blend * (end - start), np.zeros(JOINT_COUNT)])
    return observation


def _report_state(observation: dict) -> dict:
    return {
        "sim_time_s": observation["sim_time_s"],
        "physics_step": observation["physics_step"],
        "qpos": _positions(observation).tolist(),
        "base_pose_wxyz": observation["base_pose_wxyz"].tolist(),
        "evaluation_state": observation["evaluation_state"],
    }


def run(
    client: Client, instance_id: str, archive_sha256: str, *, motions: bool, trace: np.ndarray | None
) -> dict:
    descriptor = client.descriptor
    if (
        descriptor.get("scene") != "mobile.mobile_push_v1"
        or descriptor.get("backend") != "isaacsim"
        or descriptor.get("instance_id") != instance_id
        or descriptor.get("archive_sha256") != archive_sha256
        or descriptor["action"]["contract"] != CONTRACT
        or descriptor["action"]["dim"] != 2 * JOINT_COUNT
    ):
        raise ValueError(
            "The endpoint does not describe the requested MobilePush instance and action contract"
        )
    horizon = descriptor["horizon"]
    if trace is not None and len(trace) > horizon:
        raise ValueError("The endpoint horizon is shorter than the trace")
    if motions:
        needed = sum(math.ceil(seconds / descriptor["control_dt"]) for seconds in (1, 1, 3, 2))
        if horizon < needed:
            raise ValueError(f"The native motion probe needs a horizon of at least {needed} ticks")

    resets = []
    for _ in range(2):
        observation = client.reset()["observation"]
        audit = observation["reset_audit"]
        if audit["status"] != "reset_state_verified" or observation["physics_step"] != 0:
            raise RuntimeError("The endpoint did not return a zero-step frozen snapshot audit")
        resets.append(audit)
    report = {
        "instance_id": instance_id,
        "archive_sha256": archive_sha256,
        "action_contract": CONTRACT,
        "control_dt": descriptor["control_dt"],
        "physics_dt": descriptor["physics_dt"],
        "resets": resets,
        "motions": {},
    }
    for name, offsets in MOTIONS.items() if motions else ():
        initial = client.reset()["observation"]
        qpos = _positions(initial)
        joint_names = descriptor["joint_names"]["autolife"]
        indices = [joint_names.index(joint) for joint in offsets]
        targets = qpos.copy()
        targets[indices] += list(offsets.values())
        before = _move(client, qpos, qpos, duration=1.0, settle=1.0)
        after = _move(client, qpos, targets, duration=3.0, settle=2.0)
        measured = _positions(after)[indices]
        error = float(np.max(np.abs(measured - targets[indices])))
        displacement = np.abs(measured - _positions(before)[indices])
        outcome = {
            "max_target_error": error,
            "measured_joint_displacement": dict(zip(offsets, displacement.tolist(), strict=True)),
            "passed": error <= 0.05 and bool(np.all(displacement > 0.03)),
        }
        if name == "base":
            moved = math.dist(before["base_pose_wxyz"][:3], after["base_pose_wxyz"][:3])
            outcome["base_translation_m"] = moved
            outcome["passed"] &= moved > 0.10
        report["motions"][name] = outcome

    if trace is not None:
        initial = client.reset()["observation"]
        for action in trace:
            final = _step(client, action)
        report["trace"] = {
            "ticks": len(trace),
            "initial": _report_state(initial),
            "final": _report_state(final),
        }
    report["passed"] = all(item["passed"] for item in report["motions"].values())
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="127.0.0.1:50051")
    parser.add_argument("--instance", required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--motions", action="store_true", help="also run the source base and arm motion checks"
    )
    parser.add_argument("--trace", type=Path, help="also replay an .npy array of (ticks, 72) motor targets")
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds allowed for each RPC")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must name a new report file")
    trace = trace_hash = None
    if args.trace is not None:
        data = args.trace.read_bytes()
        trace_hash = hashlib.sha256(data).hexdigest()
        trace = np.load(io.BytesIO(data), allow_pickle=False)
        if (
            not isinstance(trace, np.ndarray)
            or trace.ndim != 2
            or trace.shape[1] != 2 * JOINT_COUNT
            or not len(trace)
            or trace.dtype.kind not in "iuf"
            or not np.isfinite(trace).all()
        ):
            parser.error("--trace must contain a nonempty finite numeric (ticks, 72) array")
    with Client(args.endpoint, timeout=args.timeout) as client:
        report = run(client, args.instance, args.archive_sha256, motions=args.motions, trace=trace)
    if trace_hash is not None:
        report["trace"]["sha256"] = trace_hash
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
