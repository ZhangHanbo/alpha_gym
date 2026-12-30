"""Replay every E0.8 native command and audit the simulator's contact and tracking stops."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from alpha_gym.data_engine.evaluation.route_acquisition import image_pin, map_jobs, pinned
from alpha_gym.data_engine.evaluation.route_analysis import _check_trace
from alpha_gym.data_engine.evaluation.route_replication import (
    VIEWS,
    _runtime,
    _start,
    implementation,
    schedule,
)
from alpha_gym.data_engine.harness.adapters.franka_photometry import correct
from alpha_gym.data_engine.recording import sha
from alpha_gym.data_engine.util import digest, rows, write
from alpha_gym.simulations.controllers import JOINT_POSITION
from alpha_gym.simulations.runtime_v2 import ActionCommand


def violations(runtime):
    """Explain actual contact points with exactly the native monitor's two penetration tolerances."""
    world = runtime.world
    monitor = runtime.supervisor.collisions
    result = []
    for point in world.p.getContactPoints(physicsClientId=world.client):
        for i, j, link in ((1, 2, 3), (2, 1, 4)):
            body, other, index = map(int, (point[i], point[j], point[link]))
            robot = next((r for r in world.robots.values() if r.body_id == body), None)
            if robot is None or (other == world.table_id and index == -1):
                continue
            obj = world.body_name(other)
            allowed = index in robot.fingertip_link_ids and monitor.contact_is_allowed(robot.name, obj)
            tol = (
                world.config.allowed_finger_penetration_m
                if allowed
                else world.config.forbidden_penetration_tolerance_m
            )
            if point[8] < -tol:
                result.append(
                    dict(
                        arm=robot.name,
                        link=robot.link_name_by_index.get(index, str(index)),
                        other=obj,
                        depth_m=-point[8],
                        tolerance_m=tol,
                        permitted_grasp=allowed,
                    )
                )
    return result


def _verify(runtime, trial, folder, pairs):
    path = folder / f"{trial['key']}-{trial['arm']}.jsonl"
    if trial["status"] != "observed" or sha(path) != trial["trace"]:
        raise ValueError("Unobserved or changed journal")
    _check_trace(folder, trial)
    frames = Counter((step, pin) for step, pin in trial["frames"])
    contacts = []
    scales = []
    codes: Counter = Counter()
    final = {}
    stream = iter(rows(path))

    def check_frame(step):
        if any(i == step for i, _ in frames):
            frame = runtime.render("base_0_rgb").rgb
            if trial["arm"] == "calibrated":
                frame = correct(frame, pairs)
            key = (step, image_pin(frame))
            if key not in frames:
                raise ValueError(f"Frame divergence at {step}")
            del frames[key]

    check_frame(0)
    for i in range(trial["steps"]):
        command = np.asarray(next(stream)["command"], dtype=np.float64)
        expected = next(stream)
        if expected["safety"]:
            runtime.supervisor.physics_observers.append(lambda: contacts.extend(violations(runtime)))
        step = runtime.step(ActionCommand(command, JOINT_POSITION, "joint"))
        info = step.info
        proprio = step.observation["policy"]["proprio"]
        actual = dict(
            step=info["control_step"],
            proprio=proprio,
            success=info["success"],
            terminated=step.terminated,
            truncated=step.truncated,
            safety=info["safety_violation"],
            ordered=info["program"]["ordered_coverage_complete"],
            failure=info["program"].get("failure_code"),
        )
        if digest(actual) != digest(expected):
            raise ValueError(f"Action replay diverged at {i + 1}")
        check_frame(i + 1)
        supervisor = info["supervisor"]
        scales.append(supervisor["executed_scale"])
        codes.update(e["code"] for e in supervisor["safety_events"])
        if i + 1 == trial["steps"]:
            delta = np.abs(command.reshape(2, 9)[:, :7] - np.asarray(proprio).reshape(2, 8)[:, :7])
            final = dict(
                max_joint_error_rad=float(delta.max()),
                executed_scale=scales[-1],
                safety_codes=[e["code"] for e in supervisor["safety_events"]],
                violating_physics_steps=info["contact_metrics"]["violating_physics_steps"],
            )
    if frames or bool(contacts) != trial["safety"]:
        raise ValueError("Unmatched frames or physical violations")
    if trial["reason"] == "tracking_error" and final["max_joint_error_rad"] <= 0.11:
        raise ValueError("Tracking stop did not cross the controller threshold")
    return dict(
        steps=len(scales),
        camera_reads=len(trial["frames"]),
        minimum_scale=min(scales, default=None),
        supervisor_events=dict(codes),
        final=final,
        contacts=contacts,
    )


def _job(job):
    row, audit, trial, folder, pairs = job
    base = dict(
        key=row["key"], arm=trial["arm"], reason=trial["failure"] or trial["reason"], stage=trial["stage"]
    )
    try:
        with _runtime(row) as runtime:
            _, _, actual = _start(runtime, row)
            if actual != audit:
                raise ValueError("Reset mismatch")
            return dict(**base, matched=True, **_verify(runtime, trial, folder, pairs))
    except Exception as exc:
        return dict(**base, matched=False, error=type(exc).__name__, detail=str(exc))


def replay(root, pin, workers):
    folder = root / "replication"
    report = pinned(folder / "report.json", pin)
    trials = pinned(folder / "rollouts/results.json", report["execution"])
    capture = pinned(folder / "acquired.json", trials["acquisition"])
    plan = pinned(folder / "plan.json", capture["plan"])
    if plan["schedule"] != schedule() or plan["code"] != implementation() or report["provisional"]:
        raise ValueError("Original run is incomplete or changed")
    expected = [(r["key"], view) for r in plan["schedule"] for view in VIEWS]
    if [(t["key"], t["arm"]) for t in trials["results"]] != expected:
        raise ValueError("Incomplete command replay population")
    out = folder / "action-replay.json"
    if out.exists():
        raise FileExistsError(out)
    jobs = [
        (plan["schedule"][i // 2], capture["audits"][i // 2], trial, folder / "rollouts", plan["calibration"])
        for i, trial in enumerate(trials["results"])
    ]
    results = map_jobs(_job, jobs, workers)
    data = dict(
        report=pin,
        attempts=len(results),
        matched=sum(r["matched"] for r in results),
        steps=sum(r.get("steps", 0) for r in results),
        records=results,
    )
    write(out, data)
    print(digest(data), data["matched"], data["attempts"], data["steps"])
    return int(data["matched"] != data["attempts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--expected-digest", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    raise SystemExit(replay(args.root, args.expected_digest, args.workers))
