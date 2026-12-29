"""Push a plate or cheese packet across the table to the visible stove apron.

An upright closed hand slides a plate from the inside of the lip. The
cabinet obstructs a full-width approach from behind the plate. When the
plate starts beside the rack, approach from above with the wrist turned
and leave the burner side before advancing.
"""

from __future__ import annotations

import re

import numpy as np

from .libero_setting import _point

PLATE = "plate on worktop"
CHEESE = "cheese packet"
STOVE = "burner surface"
PATHS = {
    "slide_plate": ("locate", "locate", *("move_to_pose",) * 6),
    "slide_cheese": ("locate", "locate", *("move_to_pose",) * 3),
}


def requested(instruction):
    text = " ".join(instruction.lower().replace("’", "'").strip().rstrip(".").split())
    match = re.fullmatch(
        r"(?:push|move) (?:the )?(plate|cream cheese) to (?:the )?(?:front of (?:the )?stove|stove's front)",
        text,
    )
    if not match:
        return None
    return "slide_plate" if match[1] == "plate" else "slide_cheese"


def trajectory(goal, source, target, *, depth=0.0):
    """Contact heights, standoff and lateral alignment relative to the measured objects."""
    delta = target[:2] - source[:2]
    distance = np.linalg.norm(delta)
    if (
        goal not in PATHS
        or not np.isfinite([source, target]).all()
        or not 0.035 < distance < 0.46
        or abs(source[2] - target[2]) > 0.050
        or delta[1] <= 0.025
    ):
        raise ValueError("inconsistent_table_measurements")
    if goal == "slide_cheese":
        direction = delta / distance
        point = np.r_[source[:2] - 0.064 * direction, source[2] + depth]
        end = np.r_[target[:2] - 0.022 * direction, point[2]]
        return 0.0, (
            ("approach", point + [0, 0, 0.150], 0.035),
            ("lower", point, 0.030),
            ("push", end, 0.013),
        )
    rack_side = delta[0] > 0.060
    x, y = target[:2]
    z = source[2] + (0.012 if rack_side else 0.013) + depth
    entry = np.r_[source[:2], z]
    if rack_side:
        entry += [0.005, 0.012, 0]
        first = [x + 0.012, y - 0.140]
        lane = x + 0.020
    else:
        lane = source[0] + 0.016
        first = [lane, y - 0.096]
    return (-np.pi / 2 if rack_side else 0.0), (
        ("approach", entry + [0, 0, 0.150], 0.035),
        ("lower", entry, 0.030),
        ("advance", np.r_[first, z], 0.032),
        ("slide", np.r_[lane, y + 0.036, z], 0.032),
        ("recenter", np.r_[lane - 0.003, y - 0.003, z - 0.002], 0.026),
        ("align", np.r_[x + (0.037 if rack_side else -0.037), y + 0.005, z - 0.002], 0.029),
    )


def push(ctx, goal):
    if not goal or requested(ctx.obs["instruction"]) != goal:
        return "unsupported"
    obj = ctx.call("locate", query=PLATE if goal == "slide_plate" else CHEESE)
    if obj["status"] != "success":
        return obj["status"]
    stove = ctx.call("locate", query=STOVE)
    if stove["status"] != "success":
        return stove["status"]
    try:
        # The clear table region begins one burner radius beyond the edge.
        yaw, stages = trajectory(goal, _point(obj), _point(stove) + [0.210, 0, 0])
    except ValueError:
        return "uncertain"
    hand = [0.0, np.cos(yaw / 2), np.sin(yaw / 2), 0.0]
    for phase, point, speed in stages:
        result = ctx.adapter.stage(phase, point, hand, "closed", 60, speed)
        if result["status"] != "success":
            return result["status"]
    return "uncertain"
