"""Turn a visible dial on a countertop oven, using only public camera and joint feedback."""

from __future__ import annotations

from math import pi

import numpy as np

from . import kitchen_burner, kitchen_oven_fit
from .kitchen_pull import Phase
from .kitchen_slide import RETREAT

TIMER = "toaster_timer_running"
HEAT = "toaster_heat_changed"
QUERIES = {TIMER: "toaster oven timer dial", HEAT: "toaster oven temperature dial"}
INSTRUCTIONS = {
    "turn on the toaster oven by setting the timer": TIMER,
    "increase the toaster oven temperature": HEAT,
    "decrease the toaster oven temperature": HEAT,
}
METHODS = {"robot_rgbd": "counter_dial_rgbd_v1", "benchmark_rgb": "counter_dial_rgb_v1"}
FIELDS = {"status", "method", "frame", "position", "angle_rad", "pitch"}
PATH = ("locate", "move_base", "locate", *("move_to_pose",) * 11)


def direction(text):
    normalized = " ".join(text.lower().split()).rstrip(".")
    if normalized not in INSTRUCTIONS:
        raise ValueError("inconsistent_dial_instruction")
    return -1 if normalized.startswith("decrease") else 1


def valid(result):
    if (
        set(result) != FIELDS
        or result["frame"] != "robot_base"
        or result["method"] not in METHODS.values()
        or result["status"] != "success"
        or not isinstance(result["position"], list)
        or len(result["position"]) != 3
        or not all(
            type(x) in (float, int) for x in [*result["position"], result["angle_rad"], result["pitch"]]
        )
    ):
        return False
    x, y, z = result["position"]
    return (
        0.22 < x < 0.62
        and abs(y) < 0.49
        and 0.24 < z < 0.66
        and -pi / 2 <= result["angle_rad"] < pi / 2
        and abs(result["pitch"]) <= 0.32
    )


def locate(goal, *, cloud=None, views=None):
    if goal not in QUERIES or (cloud is None and (goal == HEAT or views is None)):
        raise ValueError("missing_dial_measurements")
    pos, yaw, tilt = kitchen_oven_fit.dial(goal == TIMER, cloud=cloud, views=views)
    result = dict(
        status="success",
        frame="robot_base",
        position=pos.tolist(),
        angle_rad=yaw,
        pitch=tilt,
        method=METHODS["benchmark_rgb" if cloud is None else "robot_rgbd"],
    )
    if not valid(result):
        raise ValueError("invalid_dial_position")
    return result


def translation(pos):
    """Move a near-centre dial to the working side of the elbow."""
    x, y, z = pos
    if x >= 0.395 or not -0.168 < y < 0.045 or z >= 0.48:
        return [0.0, 0.0]
    return [-RETREAT, float(max(2, round((y + 0.275) / RETREAT))) * RETREAT]


def reposition(ctx, command, *, dx, dy, dyaw):
    if command is None or not any(command) or dyaw != 0 or [dx, dy] != command:
        return dict(status="refused", reason="unsupported_base_delta")
    steps = 0
    for action in kitchen_burner.actions(dx, dy):
        ctx.step(action)
        steps += 1
    return dict(status="success", steps_executed=steps)


def route(point, yaw, pitch, amount, *, start=0.0):
    """Rotate about the measured fin. The positive control axis faces into the appliance."""
    x, y, z = point
    yield Phase([0.337, -0.24, 0.506], -0.55, 0.0, 60, start, False, "clearance")
    yield Phase(
        [max(0.277, x - 0.07), min(y, -0.111), max(z + 0.075, 0.443)],
        -0.87,
        yaw * 0.35,
        60,
        start,
        False,
        "clearance",
    )
    yield Phase([x - 0.059, y, z + 0.031], pitch, yaw, 45, start, False, "approach")
    yield Phase(point, pitch, yaw, 48, start, False, "align")
    yield Phase(point, pitch, yaw, 23, start, True, "grasp", True)
    for turn in np.linspace(0, amount, 7)[1:]:
        yield Phase(point, pitch, yaw - float(turn), 21, start + float(turn), True, "turn")


def _measure(ctx, goal):
    first = ctx.call("locate", query=QUERIES[goal])
    if not valid(first):
        return None
    dx, dy = translation(first["position"])
    if not dx:
        return first
    if ctx.call("move_base", dx=dx, dy=dy, dyaw=0.0)["status"] != "success":
        return None
    fresh = ctx.call("locate", query=QUERIES[goal])
    expected = np.subtract(first["position"], [dx, dy, 0])
    if not valid(fresh) or np.linalg.norm(fresh["position"] - expected) > 0.017:
        return None
    if abs(np.sin(fresh["angle_rad"] - first["angle_rad"])) > 0.32:
        return None
    return fresh


def perform(ctx, goal):
    reading = _measure(ctx, goal)
    if reading is None:
        return "uncertain"
    x, y, z = reading["position"]
    yaw = reading["angle_rad"]
    sign = direction(ctx.obs["instruction"])
    amount = 0.85 if goal == TIMER else sign * 1.24
    tilt = reading["pitch"]
    pitch = -pi / 2 - tilt
    if z < 0.375:
        pitch = -1.26 if abs(yaw) > 0.5 else -1.16
    if yaw > 0.75 and y > 0:
        yaw -= pi
    if yaw < -1 and y < 0:
        yaw += pi
    point = [x - 0.003 * np.cos(tilt), y, z - 0.003 * np.sin(tilt)]
    for phase in route(point, yaw, pitch, amount):
        result = ctx.call(
            "move_to_pose",
            position=phase.position,
            yaw=phase.yaw,
            pitch=phase.pitch,
            steps=phase.steps,
            closed=phase.closed,
            settle=phase.hold,
            tolerance=0.004,
        )
        if phase.name == "grasp" and not 0.003 < result.get("gripper_width_m", 0) < 0.069:
            return "uncertain"
        if result["status"] == "success":
            continue
        margin = 0.10 if phase.name == "clearance" else 0.023
        if (
            result.get("reason") != "pose_not_reached"
            or result["position_error_m"] > margin
            or result["rotation_error_rad"] > 0.65
        ):
            return result["status"]
    return "uncertain"
