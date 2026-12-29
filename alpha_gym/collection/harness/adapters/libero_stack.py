"""Nest two visually identified bowls, then lift both rims for the tray transfer."""

from __future__ import annotations

from . import libero_counter
from .libero_setting import _point

_MOVE = libero_counter.PATH[2:]
PATH = ("locate", "locate", "locate", *_MOVE, *_MOVE[:4], "move_to_pose", *_MOVE[4:])
ORDERS = {
    f"stack the {upper} bowl on the {lower} bowl and place them in the tray": (
        upper + " serving bowl",
        lower + " serving bowl",
    )
    for upper, lower in (("left", "right"), ("right", "left"))
}


def requested(instruction):
    return ORDERS.get(" ".join(instruction.lower().strip().rstrip(".").split()))


def trajectory(order, upper, lower, tray):
    first, second = order
    left, right = (_point(v) for v in ((upper, lower) if first.startswith("left") else (lower, upper)))
    if not 0.115 < right[1] - left[1] < 0.32 or abs(left[2] - right[2]) > 0.012:
        raise ValueError("ambiguous_bowl_pair")
    if _point(tray)[1] < right[1] + 0.08:
        raise ValueError("ambiguous_tray")
    for phase, pos, grip, steps, speed in libero_counter.trajectory(first, second, upper, lower):
        if phase == "lower":
            pos = pos - [0, 0, 0.012]
        yield phase, pos, grip, steps, speed
    for phase, pos, grip, steps, speed in libero_counter.trajectory(second, "tray", lower, tray):
        # Grip across the nested walls. Split the loaded traverse to allow
        # the servo to settle without raising its per-call step limit.
        if pos is not None:
            pos = pos + [0, -0.002, 0.004]
            if phase in ("lift", "transport", "lower"):
                speed = 0.020
            if phase == "transport":
                via = pos.copy()
                via[:2] = (via[:2] + _point(lower)[:2] + [0, 0.045]) * 0.5
                yield "via", via, grip, steps, speed
        yield phase, pos, grip, steps, speed


def execute(ctx):
    order = requested(ctx.obs["instruction"])
    if not order:
        return "unsupported"
    items = []
    for name in (*order, "tray"):
        seen = ctx.call("locate", query=name)
        if seen["status"] != "success":
            return seen["status"]
        items.append(seen)
    try:
        stages = list(trajectory(order, *items))
    except ValueError:
        return "uncertain"
    for phase, pos, grip, steps, speed in stages:
        result = ctx.adapter.stage(phase, pos, [0.0, 1.0, 0.0, 0.0], grip, steps, speed)
        if result["status"] != "success":
            return result["status"]
        if (
            phase in ("lift", "via", "transport")
            and not 0.002 <= result["measurements"]["gripper_width_m"] <= 0.068
        ):
            return "uncertain"
    return "uncertain"
