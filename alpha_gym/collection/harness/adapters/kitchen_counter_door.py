"""Pull the visible horizontal rail of a countertop oven in the arm frame."""

from __future__ import annotations

from math import cos, pi, sin

import numpy as np

from . import kitchen_oven_fit, kitchen_pull
from .kitchen_pull import Phase
from .kitchen_slide import RETREAT

OPEN = "toaster_oven_open"
QUERY = "toaster oven door handle"
INSTRUCTION = "open the toaster oven door"
METHODS = {"robot_rgbd": "counter_rail_rgbd_v1", "benchmark_rgb": "counter_rail_rgb_v1"}
FIELDS = {"status", "method", "frame", "position", "pivot", "travel_rad"}
PULLS = 8
PATH = ("locate", "move_base", "locate", *("move_to_pose",) * (4 + PULLS))


def valid(result):
    if (
        set(result) != FIELDS
        or result["status"] != "success"
        or result["frame"] != "robot_base"
        or result["method"] not in METHODS.values()
        or type(result["travel_rad"]) not in (int, float)
        or not 1.33 <= result["travel_rad"] <= 1.58
    ):
        return False
    for p in (result["position"], result["pivot"]):
        if not isinstance(p, list) or len(p) != 3 or not all(type(x) in (float, int) for x in p):
            return False
    x, y, z = result["position"]
    cx, cy, cz = result["pivot"]
    return (
        0.21 < x < 0.63
        and abs(y) < 0.43
        and 0.36 < z < 0.56
        and 0.005 < cx - x < 0.086
        and abs(cy - y) < 0.055
        and 0.216 < cz < 0.35
        and 0.119 < z - cz < 0.31
    )


def locate(*, cloud=None, views=None):
    handle, hinge, travel = kitchen_oven_fit.rail(cloud=cloud, views=views)
    result = dict(
        status="success",
        frame="robot_base",
        method=METHODS["benchmark_rgb" if cloud is None else "robot_rgbd"],
        position=handle.tolist(),
        pivot=hinge.tolist(),
        travel_rad=travel,
    )
    if not valid(result):
        raise ValueError("unreachable_oven_rail")
    return result


def translation(bar):
    """Leave room for the door to come forward without crossing the shoulder."""
    x, y, _ = bar
    return [-max(1, round((0.50 - x) / RETREAT)) * RETREAT, round((y + 0.268) / RETREAT) * RETREAT]


def path(pivot, handle, travel, *, start=0.0, pitch=None, tilt=0.215, depth=0.0, yaw=-pi / 2):
    """Track the rail along a short arc. Keep the wrist above the countertop."""
    x, y, z = handle
    if pitch is None:
        pitch = -1.19 if pivot[2] > 0.305 else -1.26
    offset, radius = x + depth - pivot[0], z - pivot[2]
    yield Phase([0.337, -0.24, 0.506], -0.55, 0.0, 64, start, False, "clearance")
    yield Phase([x - 0.076, y, z + 0.012], pitch, yaw, 58, start, False, "approach")
    yield Phase([x + depth, y, z], pitch, yaw, 37, start, False, "align")
    yield Phase([x + depth, y, z], pitch, yaw, 18, start, True, "grasp", True)
    # Stop before the mechanical limit. The native task checks the actual joint.
    for a in np.linspace(start, travel * 0.999, PULLS + 1)[1:]:
        angle = float(a) - start
        px = pivot[0] + offset * cos(angle) - radius * sin(angle)
        pz = pivot[2] + radius * cos(angle) + offset * sin(angle)
        yield Phase([px, y, pz], pitch - tilt * angle, yaw, 11, float(a), True, "pull")


def perform(ctx):
    first = ctx.call("locate", query=QUERY)
    if not valid(first):
        return "uncertain"
    dx, dy = translation(first["position"])
    if ctx.call("move_base", dx=dx, dy=dy, dyaw=0.0)["status"] != "success":
        return "uncertain"
    current = ctx.call("locate", query=QUERY)
    if not valid(current) or current["method"] != first["method"]:
        return "uncertain"
    for key in ("position", "pivot"):
        expected = np.subtract(first[key], [dx, dy, 0])
        if np.linalg.norm(current[key] - expected) > 0.018:
            return "uncertain"
    if abs(first["travel_rad"] - current["travel_rad"]) > 0.055:
        return "uncertain"
    return kitchen_pull.track(ctx, path(current["pivot"], current["position"], current["travel_rad"]))
