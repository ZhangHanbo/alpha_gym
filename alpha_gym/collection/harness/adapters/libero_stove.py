"""Turn a visible burner knob with the parallel jaws using only public feedback."""

from __future__ import annotations

import re

import numpy as np

PATH = ("locate", "move_to_pose", "move_to_pose", "set_gripper", *("move_to_pose",) * 4)


def requested(instruction):
    match = re.fullmatch(r"(?:turn|switch) (on|off) the stove[.]?", " ".join(instruction.lower().split()))
    return f"stove_{match[1]}" if match else None


def _hand(angle, pitch):
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    r = (
        Rotation.from_euler("Z", angle)
        * Rotation.from_quat([1.0, 0.0, 0.0, 0.0])
        * Rotation.from_euler("Y", pitch)
    )
    return np.roll(r.as_quat(), 1).tolist()


def turn(ctx, goal):
    if requested(ctx.obs["instruction"]) != goal:
        return "unsupported"
    estimate = ctx.call("locate", query="stove knob")
    if estimate["status"] != "success":
        return estimate["status"]
    result = adjust(ctx, goal, estimate)
    return "uncertain" if result == "success" else result


def adjust(ctx, goal, estimate, *, release=False):
    """Execute the wrist trajectory. The simulator alone verifies ignition."""
    center = np.asarray(estimate.get("position"), dtype=float)
    direction = np.asarray(estimate.get("direction"), dtype=float)
    if (
        center.shape != (3,)
        or direction.shape != (3,)
        or not (np.isfinite(center).all() and np.isfinite(direction).all())
    ):
        return "uncertain"
    initial = np.arctan2(direction[1], direction[0])
    if abs(direction[2]) > 0.08 or abs(np.linalg.norm(direction) - 1.0) > 0.03 or not -0.1 <= initial <= 2.3:
        return "uncertain"
    pitch = -0.25 if center[0] < -0.30 else 0.0
    # Allow the pad to slip a little on the knob. A motion command is
    # never treated as proof of ignition or shutoff.
    start = initial - (np.pi if initial > 1.9 else 0.0)
    end = start - initial + (1.02 if goal == "stove_on" else -0.58)
    stages = [
        ("approach", 0.155, start, "open", 60),
        ("descend", 0.036, start, "open", 59),
        ("squeeze", None, start, "closed", 14),
        *(("turn", 0.036, a, "closed", 16 if release else 48) for a in np.linspace(start, end, 5)[1:]),
    ]
    if release:
        stages.extend([("release", None, end, "open", 12), ("retreat", 0.165, end, "open", 52)])
    for name, height, angle, grip, budget in stages:
        point = None if height is None else center + [-0.004 * np.cos(angle), -0.004 * np.sin(angle), height]
        result = ctx.adapter.stage(name, point, _hand(angle, pitch), grip, budget, 0.040)
        if result["status"] != "success":
            return result["status"]
    return "success"
