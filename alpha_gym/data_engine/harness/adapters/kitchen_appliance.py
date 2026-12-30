"""Public control of downward and front-facing appliance buttons.

Measurements are relative to the current arm base. Reobserve after any
chassis motion. A pose receipt measures tracking alone. Only the host
can certify a lid opening or an appliance switching on.
"""

from __future__ import annotations

import math

import numpy as np

from .kitchen_control_fit import estimate
from .kitchen_pull import Phase
from .kitchen_slide import RETREAT

KETTLE = "kettle_lid_open"
COFFEE = "coffee_started"
BLENDER = "blender_on"
FIXTURES = {KETTLE: "electric_kettle", COFFEE: "coffee_machine", BLENDER: "blender"}
QUERIES = {
    KETTLE: "electric kettle lid button",
    COFFEE: "coffee machine start button",
    BLENDER: "blender power button",
}
INSTRUCTIONS = {
    "press the button to open the lid of the electric kettle": KETTLE,
    "press the button on the coffee machine to serve coffee": COFFEE,
    "turn on the blender by pressing the power button": BLENDER,
}
METHOD = "appliance_control_v1"
METHODS = {"robot_rgbd": METHOD, "benchmark_rgb": "stereo_control_v1"}
RETREATS = 3


def path(goal):
    reverse = ("move_base",) * RETREATS if goal == BLENDER else ()
    return (*reverse, "locate", *("move_to_pose",) * (5 if goal == KETTLE else 6))


def valid(goal, pos, angle):
    if not isinstance(pos, list) or len(pos) != 3 or not all(type(v) in (int, float) for v in [*pos, angle]):
        return False
    x, y, z = pos
    if not abs(y) < 0.37:
        return False
    if goal == KETTLE:
        return 0.18 < x < 0.56 and 0.33 < z < 0.52 and angle == 0.0
    if goal == COFFEE:
        return 0.235 < x < 0.58 and 0.35 < z < 0.64 and angle == -math.pi / 2
    return goal == BLENDER and 0.32 < x < 0.72 and 0.23 < z < 0.45 and -math.pi / 2 <= angle < -0.1


def locate(cloud, goal):
    pos, angle = estimate(cloud, FIXTURES[goal])
    return _measurement(goal, pos, angle, METHOD)


def stereo(views, goal):
    from . import kitchen_contours, kitchen_control_fit

    key = FIXTURES[goal]
    _, heights, pitches = kitchen_control_fit._bank(key)
    pos, params = kitchen_contours.locate(views, key, np.column_stack((heights, pitches)))
    pitch = float(np.clip(params[1], -math.pi / 2, 0.0))
    return _measurement(goal, pos, pitch, METHODS["benchmark_rgb"])


def _measurement(goal, pos, angle, method):
    if not valid(goal, pos.tolist(), angle):
        raise ValueError("invalid_control_position")
    return dict(status="success", frame="robot_base", position=pos.tolist(), angle_rad=angle, method=method)


def route(target, angle, *, over, depth, yaw, tilt):
    """Five keyframes for an overhead switch. Add a final clearance for a front panel."""
    pos = np.asarray(target)
    normal = np.array([-math.sin(angle), 0.0, -math.cos(angle)])
    pitch = angle + tilt
    yield Phase([0.30, -0.15, 0.501], -0.32 if angle < -0.5 else 0.0, 0.0, 55, 0.0, True, "clearance")
    meet = pos - normal * 0.087
    meet[2] = max(0.525, pos[2] + 0.07, meet[2])
    yield Phase(meet.tolist(), pitch, yaw, 72, 0.0, True, "clearance")
    yield Phase((pos - normal * 0.046).tolist(), pitch, yaw, 55, 0.0, True, "approach")
    yield Phase((pos - normal * depth).tolist(), pitch, yaw, 17, 0.0, True, "press", True)
    yield Phase((pos - normal * (0.112 if over else 0.122)).tolist(), pitch, yaw, 58, 0.0, True, "retreat")
    if not over:
        yield Phase([0.27, -0.1, 0.595], -0.28, 0.0, 80, 0.0, True, "clearance")


def _touch(goal, pos, angle):
    _, y, z = pos
    if goal == KETTLE:
        return route(pos, angle, over=True, depth=0.007, yaw=math.pi / 2 if y < -0.12 else 0.0, tilt=0.0)
    if goal == BLENDER:
        vertical = angle < -0.9 and y < -0.055
        return route(
            pos,
            angle,
            over=False,
            depth=0.008,
            yaw=math.pi / 2 if vertical else 0.0,
            tilt=0.45 if vertical else 0.26,
        )
    high = z > 0.5
    return route(
        pos,
        angle,
        over=False,
        depth=0.015 if high else 0.012,
        yaw=0.0 if high else math.pi / 2,
        tilt=0.26 if z > 0.54 or z < 0.47 else 0.45,
    )


def perform(ctx, goal):
    if goal == BLENDER:
        for _ in range(RETREATS):
            result = ctx.call("move_base", dx=-RETREAT, dy=0.0, dyaw=0.0)
            if result["status"] != "success":
                return result["status"]
    fix = ctx.call("locate", query=QUERIES[goal])
    if fix["status"] != "success":
        return fix["status"]
    if (
        fix.get("method") != METHODS.get(getattr(ctx, "profile", "robot_rgbd"))
        or fix.get("frame") != "robot_base"
        or not valid(goal, fix.get("position"), fix.get("angle_rad"))
    ):
        return "refused"
    for phase in _touch(goal, fix["position"], fix["angle_rad"]):
        receipt = ctx.call(
            "move_to_pose",
            position=phase.position,
            pitch=phase.pitch,
            yaw=phase.yaw,
            closed=phase.closed,
            steps=phase.steps,
            settle=phase.hold,
            tolerance=0.004,
        )
        if receipt["status"] == "success":
            continue
        limit = 0.032 if phase.name in ("press", "approach") else 0.08
        if receipt.get("reason") != "pose_not_reached" or not (
            receipt["position_error_m"] <= limit and receipt["rotation_error_rad"] <= 0.4
        ):
            return receipt["status"]
    return "uncertain"
