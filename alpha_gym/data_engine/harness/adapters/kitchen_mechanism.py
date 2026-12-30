"""Single-view-set registration and push trajectories for countertop mechanisms.

Only the observed contact (or pivot), travel and direction leave the estimator.
The filter bank has no kitchen layouts or reset-dependent quantities.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from .kitchen_control_fit import register
from .kitchen_pull import Phase

KETTLE = "kettle_lid_closed"
MIXER = "mixer_head_closed"
TOASTER = "toaster_on"
FIXTURES = {KETTLE: "electric_kettle", MIXER: "stand_mixer", TOASTER: "toaster"}
INSTRUCTIONS = {
    "close the lid of the electric kettle": KETTLE,
    "close the stand mixer head": MIXER,
    "push down the lever of the toaster to turn it on": TOASTER,
}
QUERIES = {KETTLE: "open kettle lid", MIXER: "raised stand mixer head", TOASTER: "loaded toaster lever"}
METHOD = "countertop_push_v1"
METHODS = {"robot_rgbd": METHOD, "benchmark_rgb": "stereo_push_v1"}
LENGTHS = {KETTLE: 13, MIXER: 13, TOASTER: 7}
FIELDS = {"method", "status", "frame", "position", "angle_rad", "axis_yaw_rad", "span_m"}


@lru_cache(maxsize=3)
def _bank(key):
    with np.load(Path(__file__).with_name("data") / "mechanisms.npz", allow_pickle=False) as archive:
        return archive[key].astype("f8") * 0.004, archive[key + "_params"].astype("f8") * 0.001


def valid(goal, result):
    if not isinstance(result, dict) or result.keys() != FIELDS:
        return False
    if (
        result["frame"] != "robot_base"
        or result["status"] != "success"
        or result["method"] not in METHODS.values()
    ):
        return False
    p, a, yaw, span = (result[key] for key in ("position", "angle_rad", "axis_yaw_rad", "span_m"))
    if not isinstance(p, list) or len(p) != 3 or not all(type(v) in (int, float) for v in (*p, a, yaw, span)):
        return False
    x, y, z = p
    if not abs(y) < 0.42:
        return False
    if goal == TOASTER:
        return 0.27 < x < 0.66 and 0.32 < z < 0.46 and a == yaw == 0 and 0.03 < span < 0.08
    if not (0.16 < x < 0.62 and 0.33 < z < 0.51):
        return False
    if goal == MIXER:
        return 0.95 < a < 1.58 and yaw == 0 and 0.22 < span < 0.34
    return goal == KETTLE and 1.24 < a < 1.63 and abs(yaw) < 0.9 and 0.05 < span < 0.16


def _slot(points, center, height, separation):
    """On a two-lever toaster require bread above the top of exactly one bank."""
    x, y, z = (points - center).T
    rim = (x > 0.041) & (x < 0.33) & (abs(y) < 0.20) & (z > height + 0.007) & (z < height + 0.14)
    left, right = int(np.sum(rim & (y > 0.01))), int(np.sum(rim & (y < -0.01)))
    if max(left, right) < 5 or min(left, right) * 4 > max(left, right):
        raise ValueError("ambiguous_loaded_slot")
    return separation if left > right else -separation


def locate(cloud, goal, *, images=None):
    key = FIXTURES[goal]
    votes, dimensions = _bank(key)
    points, positions, which, scores = register(cloud, key, votes, dimensions[:, 0])
    best = int(np.argmax(scores))
    center = positions[best].copy()
    height, yaw, angle, span, separation, depth, thickness, top = dimensions[which[best]]
    conflicts = (np.linalg.norm(positions - center, axis=1) > 0.024) | (
        abs(dimensions[which, 1] - yaw) > 0.25
    )
    if scores[best] < 0.33 or np.any(scores[conflicts] > scores[best] - 0.022):
        raise ValueError("ambiguous_mechanism")
    if goal == TOASTER and separation:
        try:
            loaded = _slot(points, center, top - height, separation)
        except ValueError:
            if images is None:
                raise
            from .kitchen_contours import loaded_slot

            loaded = loaded_slot(images, center, top - height, separation)
        center[1] += loaded
    return _measurement(goal, center, dimensions[which[best]], METHOD)


def stereo(views, goal):
    from . import kitchen_contours

    key = FIXTURES[goal]
    _, dimensions = _bank(key)
    name = "open_kettle" if goal == KETTLE else key
    center, params = kitchen_contours.locate(views, name, dimensions)
    if goal == TOASTER and params[4]:
        center[1] += kitchen_contours.loaded_slot(views, center, params[7] - params[0], params[4])
    return _measurement(goal, center, params, METHODS["benchmark_rgb"])


def _measurement(goal, center, params, method):
    _, yaw, angle, span, _, depth, thickness, _ = params
    if goal == TOASTER:
        center += [-depth * 0.6, 0.0, thickness + 0.006]
    elif goal == MIXER:
        # The mixer faces sideways, so the hinge runs along the robot's x axis.
        yaw = 0.0
    else:
        angle *= 0.925
    fix = dict(
        method=method,
        frame="robot_base",
        status="success",
        position=center.tolist(),
        angle_rad=float(angle),
        axis_yaw_rad=float(yaw),
        span_m=float(span),
    )
    if not valid(goal, fix):
        raise ValueError("invalid_mechanism")
    return fix


def lever(start, travel, pitch, yaw):
    """Place the closed hand just above the loaded lever and follow its slide."""
    point = np.asarray(start)
    up = np.array([0.0, 0.0, 1.0])
    yield Phase([0.30, -0.12, 0.50], pitch, yaw, 50, 0.0, True, "clearance")
    yield Phase((point + up * 0.105).tolist(), pitch, yaw, 55, 0.0, True, "approach")
    yield Phase((point + up * 0.024).tolist(), pitch, yaw, 30, 0.0, True, "align")
    for ratio, steps in ((0.0, 22), (0.55, 21), (1.0, 22)):
        q = float(ratio * travel)
        yield Phase((point - up * q).tolist(), pitch, yaw, steps, q, True, "push", ratio == 1.0)
    yield Phase((point + up * 0.095).tolist(), pitch, yaw, 38, float(travel), True, "retreat")


def cover(pivot, axis, angle, radius, offset, pitch, yaw, lateral, *, clearance=None):
    """Sweep along the normal-offset arc, keeping the hand on the moving surface."""
    start = np.asarray(pivot) + lateral * axis
    up = np.array([0.0, 0.0, 1.0])
    direction = np.cross(up, axis)

    def at(q):
        c, s = math.cos(q), math.sin(q)
        return start + radius * (direction * c + up * s) + offset * (up * c - direction * s)

    yield clearance or Phase([0.269, -0.086, 0.564], pitch, yaw, 54, angle, True, "clearance")
    contact = at(angle)
    yield Phase((contact + up * 0.066 - direction * 0.045).tolist(), pitch, yaw, 53, angle, True, "approach")
    yield Phase((contact - direction * 0.033).tolist(), pitch, yaw, 30, angle, True, "align")
    for q in np.linspace(angle, 0.0, 9):
        yield Phase(at(q).tolist(), pitch, yaw, 15 if q > 0 else 24, float(q), True, "push", bool(q == 0))
    yield Phase((at(0.0) + up * 0.092).tolist(), pitch, yaw, 48, 0.0, True, "retreat")


def route(goal, fix):
    pos, span = fix["position"], fix["span_m"]
    if goal == TOASTER:
        return lever(pos, span, -0.48, 0.0)
    angle = fix["angle_rad"]
    yaw = fix["axis_yaw_rad"]
    axis = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    if goal == KETTLE:
        return cover(pos, axis, angle, span * 0.7, 0.016, -0.20 if pos[1] < -0.09 else 0.0, 0.0, 0.0)
    if angle > 1.3 and (span < 0.265 or pos[1] < -0.23):
        # Stand off to the side before the outward approach. A short head
        # needs contact below the crown, otherwise the fingers slide over it.
        side = Phase([0.269, -0.22, 0.650], -0.36, 0.0, 54, angle, True, "clearance")
        return cover(
            pos,
            axis,
            angle,
            span * 0.89,
            0.124,
            -0.36,
            0.0,
            -0.019,
            clearance=side if pos[1] < -0.23 else None,
        )
    if angle > 1.3 and pos[1] > -0.10:
        clear = Phase([0.227, min(-0.112, pos[1] - 0.052), 0.687], -0.27, 0.75, 54, angle, True, "clearance")
        return cover(
            pos, axis, angle, min(0.256, span * 0.90), 0.116, -0.23, math.pi / 2, -0.008, clearance=clear
        )
    radius, gap = (0.264, 0.122) if angle > 1.3 else (0.194, 0.110)
    clear = Phase([0.212, -0.077, 0.676], -0.14, 0.30, 54, angle, True, "clearance")
    return cover(pos, axis, angle, radius, gap, 0.0, math.pi / 2, -0.017, clearance=clear)


def perform(ctx, goal, fix):
    if not valid(goal, fix) or fix["method"] != METHODS.get(getattr(ctx, "profile", "robot_rgbd")):
        return "refused"
    for phase in route(goal, fix):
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
        limit = 0.07 if phase.name in ("push", "align", "retreat") else 0.08
        if receipt.get("reason") != "pose_not_reached" or not (
            receipt["position_error_m"] <= limit and receipt["rotation_error_rad"] <= 0.35
        ):
            return receipt["status"]
    # A pose reached or a button contacted cannot establish task success.
    return "uncertain"
