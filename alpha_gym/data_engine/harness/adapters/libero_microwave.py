"""Plan LIBERO microwave contact paths from visible housing and handle geometry."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .libero_drawers import _hand
from .libero_setting import _point

QUERIES = ("microwave housing", "microwave door")
_MOVE = "move_to_pose"
_GRIP = "set_gripper"
_CLOSE = (_GRIP, _MOVE, _MOVE, *(_MOVE,) * 12)
PATHS = {
    "microwave_pull": ("locate", "locate", _MOVE, _MOVE, _GRIP, *(_MOVE,) * 8),
    "microwave_push": ("locate", "locate", *_CLOSE),
    "microwave_load": (
        "locate",
        "locate",
        "locate",
        _MOVE,
        _MOVE,
        _GRIP,
        *(_MOVE,) * 5,
        _GRIP,
        *(_MOVE,) * 3,
        *_CLOSE,
    ),
}


class Intent(NamedTuple):
    goal: str
    cup: str | None = None


def requested(instruction):
    text = " ".join(instruction.lower().strip().rstrip(".").split())
    if text == "open the microwave":
        return Intent("microwave_pull")
    if text == "close the microwave":
        return Intent("microwave_push")
    for cup in ("yellow and white mug", "red mug", "white mug"):
        if text in (
            f"put the {cup} in the microwave and close it",
            f"place {cup} in microwave and close door",
        ):
            return Intent("microwave_load", cup)
    return None


class Hinge(NamedTuple):
    origin: np.ndarray
    side: float
    pivot: np.ndarray
    angle: float

    def point(self, theta, radius, depth, height):
        a, b = self.side * np.cos(theta), self.side * np.sin(theta)
        return self.pivot + [a * radius - b * depth, b * radius + a * depth, height]


def estimate(housing, door, *, opening):
    origin, handle = _point(housing), _point(door)
    unit = np.asarray(housing.get("direction"), float)
    if unit.shape != (3,) or not np.isfinite(unit).all() or abs(unit[1]) < 0.98:
        raise ValueError("ambiguous_housing")
    side = float(np.sign(unit[1]))
    pivot = origin + [-0.1725 * side, -0.088 * side, 0.096]
    radial = (handle - pivot) * side
    if abs(radial[2]) > 0.015 or not 0.205 < np.linalg.norm(radial[:2]) < 0.279:
        raise ValueError("handle_outside_arc")
    angle = float(np.arctan2(radial[1], radial[0]) + np.arctan2(0.054, 0.2375))
    if opening is None:
        opening = abs(angle) < 0.12
    if opening:
        if abs(angle) > 0.12:
            raise ValueError("door_not_closed")
        # The visible handle is a better local reference for a pinch than
        # extrapolating across the entire appliance.
        pivot = handle - [0.2375 * side, -0.054 * side, 0.0]
    elif not -2.22 <= angle <= -1.18:
        raise ValueError("door_not_open")
    return Hinge(origin, side, pivot, angle)


def _pull(hinge):
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    start = _hand(yaw=np.pi / 2)
    yield "approach", hinge.point(0, 0.2375, -0.054, 0.166), start, "open", 60, 0.022
    yield "descend", hinge.point(0, 0.2375, -0.054, 0.042), start, "open", 60, 0.022
    yield "pinch", None, start, "closed", 13, 0.0
    for angle in np.linspace(-0.18, -1.48, 8):
        # Tilt the wrist progressively to keep the elbow short of full
        # extension. The gripper tracks the handle around its fixed pivot.
        tilt = float(np.clip((angle + 0.54) * 0.34, -0.31, 0.0))
        goal = Rotation.from_euler("Y", tilt) * Rotation.from_quat(np.roll(_hand(yaw=angle + np.pi / 2), -1))
        yield (
            "pull",
            hinge.point(angle, 0.2375, -0.054, 0.042),
            np.roll(goal.as_quat(), 1).tolist(),
            "closed",
            60,
            0.041,
        )


def _push(hinge):
    start = float(np.clip(hinge.angle, -2.10, -1.30))
    quat = _hand()
    yield "squeeze", None, quat, "closed", 13, 0.0
    for phase, z in (("approach", 0.170), ("descend", 0.066)):
        yield phase, hinge.point(start, 0.155, -0.081, z), quat, "closed", 60, 0.022
    for angle in np.linspace(start, 0.165, 12):
        yield "push", hinge.point(angle, 0.155, -0.047, 0.066), quat, "closed", 60, 0.041


def _load(hinge, cup, observation):
    from .libero_setting import GRASPS

    src = _point(observation)
    if hinge.side < 0 or not 0.85 < src[2] < 0.95 or np.linalg.norm(src - hinge.origin) < 0.13:
        raise ValueError("ambiguous_mug")
    # The front rim keeps the wrist away from the open panel. A housing
    # behind the mug requires a higher route over the top of the appliance.
    cross = hinge.origin[1] < src[1]
    off, z, centre = GRASPS[cup]
    if cup == "yellow and white mug" and not cross:
        off = -0.024
    grip = src + [0, off, z]
    pitch, sign, x, y, height = {
        "white mug": (1.36, -1.0, -0.063, -0.091, 0.118),
        "red mug": (1.43, 1.0, -0.040, -0.088, 0.087),
        "yellow and white mug": (1.43, 1.0, -0.040, -0.096, 0.102),
    }[cup]
    if cross:
        pitch, sign, x, y, height = 1.24, 1.0, -0.052, -0.096, 0.118
    yaw = 1.57 * sign
    lateral = x - sign * (off - centre)
    target = hinge.origin + [lateral, y, height]
    entry = hinge.origin + [lateral, -0.204, height]
    above = 1.255 if cross else 1.190
    carry = np.r_[0.5 * (grip[:2] + entry[:2]), above]
    turn = np.r_[entry[:2], 1.20 if cross else above]
    drop = 0.020 if cup != "yellow and white mug" or cross else 0.003
    for phase, pos, angle, closed, speed in (
        ("approach", grip + [0, 0, 0.145], 0.0, False, 0.036),
        ("descend", grip, 0.0, False, 0.022),
        ("pinch", None, 0.0, True, 0.0),
        ("lift", np.r_[grip[:2], above], 0.0, True, 0.032),
        ("carry", carry, pitch, True, 0.035),
        ("turn", turn, 1.05 if cross else pitch, True, 0.029),
        ("lower", entry, pitch, True, 0.017),
        ("insert", target, pitch, True, 0.015),
        ("release", None, pitch, False, 0.0),
        ("free", target + [0, 0.004, -drop], pitch, False, 0.014),
        ("withdraw", entry - [0, 0, drop], pitch, False, 0.017),
        ("retreat", turn, 0.54 if cross else pitch, False, 0.030),
    ):
        q = _hand(pitch=angle, yaw=yaw if angle else 0.0)
        yield phase, pos, q, "closed" if closed else "open", 60 if pos is not None else 14, speed


def execute(ctx, goal):
    intent = requested(ctx.obs["instruction"])
    if not intent or intent.goal != goal:
        return "unsupported"
    measurements = []
    for query in QUERIES:
        seen = ctx.call("locate", query=query)
        if seen["status"] != "success":
            return seen["status"]
        measurements.append(seen)
    opening = goal == "microwave_pull"
    try:
        hinge = estimate(*measurements, opening=opening)
    except ValueError:
        return "uncertain"
    motions = list(_pull(hinge) if opening else _push(hinge))
    if intent.cup:
        seen = ctx.call("locate", query=intent.cup)
        if seen["status"] != "success":
            return seen["status"]
        try:
            motions = [*_load(hinge, intent.cup, seen), *motions]
        except ValueError:
            return "uncertain"
    for phase, point, quat, grip, budget, speed in motions:
        result = ctx.adapter.stage(phase, point, quat, grip, budget, speed)
        if result["status"] != "success":
            return result["status"]
        if (
            not intent.cup
            and phase in ("pinch", "pull")
            and not 0.009 < result["measurements"]["gripper_width_m"] < 0.046
        ):
            return "uncertain"
        if (
            intent.cup
            and phase in ("pinch", "lift", "turn", "insert")
            and not 0.002 < result["measurements"]["gripper_width_m"] < 0.045
        ):
            return "uncertain"
    return "uncertain"
