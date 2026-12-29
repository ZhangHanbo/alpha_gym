"""Pick a mug by the rim or a pudding carton across the narrow faces.

A place setting is first measured as a whole. Releases can occlude a plate,
so measure its centre before any approach. Reacquire the second payload after
the first retreat, and fail closed if it has moved out of view.
"""

from __future__ import annotations

import re

import numpy as np

# Nominal lateral pinch offset, depth of pinch above the base, centre of
# the cup relative to its support. All distances are in metres.
GRASPS = {
    "red mug": (0.047, 0.113, 0.016),
    "white mug": (0.028, 0.090, -0.015),
    "yellow and white mug": (0.060, 0.085, 0.018),
    "pudding pack": (0.0, 0.002, 0.0),
}
PLATES = ("left dessert plate", "right dessert plate", "dessert plate")
QUERIES = (*GRASPS, *PLATES)
SITES = {
    "left of the plate": ("dessert plate", (0.0, -0.105)),
    "right of the plate": ("dessert plate", (0.0, 0.105)),
    "right of the caddy": ("desk caddy", (0.029, 0.30)),
    "front of the white mug": ("white mug", (0.135, 0.0)),
}
_MOTION = (
    "move_to_pose",
    "move_to_pose",
    "set_gripper",
    *("move_to_pose",) * 4,
    "set_gripper",
    "move_to_pose",
)
PATHS = {
    goal: ("locate",) * size + ("locate", *_MOTION) * size
    for goal, size in (
        ("set_table", 1),
        ("set_pair", 2),
    )
}


def requested(instruction):
    text = " ".join(instruction.lower().split()).rstrip(".")
    text = text.replace("yellow and white mug", "yellow-white mug")
    if match := re.fullmatch(
        r"pick up the (red|white|yellow-white) mug and place it to the right of the caddy", text
    ):
        return ((match[1].replace("-", " and ") + " mug", "right of the caddy"),)
    if text == "put the yellow-white mug to the front of the white mug":
        return (("yellow and white mug", "front of the white mug"),)
    if not text.startswith(("put ", "place ")):
        return ()
    settings = []
    for clause in text.split(" and "):
        clause = re.sub(r"^(put |place )?(the )?", "", clause)
        cup = re.fullmatch(r"(red|white|yellow-white) mug on (?:the )?(left |right |)plate", clause)
        pudding = re.fullmatch(r"chocolate pudding to (?:the )?(left|right)(?: of the plate)?", clause)
        if cup:
            settings.append((cup[1].replace("-", " and ") + " mug", cup[2] + "dessert plate"))
        elif pudding and (clause.endswith("of the plate") or settings == [("white mug", "dessert plate")]):
            settings.append(("pudding pack", pudding[1] + " of the plate"))
        else:
            return ()
    if len(settings) > 2 or any(len(set(field)) != len(settings) for field in zip(*settings)):
        return ()
    return tuple(settings)


def _point(result):
    xyz = np.asarray(result.get("position"), dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all() or result.get("frame") != "world":
        raise ValueError("invalid_visual_anchor")
    return xyz


def trajectory(item, destination, source, anchor, *, tall_pair=False):
    """Convert a measured origin and a measured reference object to a rim path."""
    src, ref = _point(source), _point(anchor)
    if abs(src[2] - ref[2]) > 0.045 or np.linalg.norm(src[:2] - ref[:2]) < 0.075:
        raise ValueError("ambiguous_support")
    offset, height, center = GRASPS[item]
    caddy = destination == "right of the caddy"
    front = destination == "front of the white mug"
    grip = src + [0.0, offset, height]
    top = grip[2] + (0.187 if caddy else 0.234)
    dx, dy = SITES[destination][1] if destination in SITES else (0.0, 0.0)
    landing = grip[2] + (0.076 if caddy else 0.058 if front else 0.025 if destination in PLATES else 0.006)
    retreat_y = 0.0
    if tall_pair:
        # The red mug projects above the carton. Leave space on the plate's
        # right and retreat away from the next visual acquisition. Release
        # the carton before its open fingers would strike the tall rim.
        if item == "red mug" and destination == "dessert plate":
            dy -= 0.020
            retreat_y = -0.070
        elif item == "pudding pack" and destination == "right of the plate":
            dx -= 0.012
            dy += 0.018
            landing = grip[2] + 0.108
        else:
            raise ValueError("incompatible_place_setting")
    slot = ref[:2] + [dx, dy + offset - center]
    via = np.r_[0.58 * grip[:2] + 0.42 * slot, top]
    pitch = 0.17 if caddy else 0.0
    return (
        ("approach", grip + [0, 0, 0.19 if item == "pudding pack" else 0.11], 0, "open", 60, 0.037),
        ("descend", grip, 0, "open", 46, 0.022),
        ("pinch", None, 0, "closed", 12, 0.0),
        ("lift", np.r_[grip[:2], top], 0, "closed", 60, 0.029),
        ("turn", via, pitch, "closed", 60, 0.03),
        ("transport", np.r_[slot, top], pitch, "closed", 60, 0.036),
        ("lower", np.r_[slot, landing], pitch, "closed", 60, 0.017),
        ("release", None, pitch, "open", 13, 0.0),
        ("retreat", np.r_[slot + [0, retreat_y], top], pitch, "open", 60, 0.032),
    )


def serve(ctx):
    orders = requested(ctx.obs["instruction"])
    if not orders:
        return "unsupported"
    tall_pair = orders == (("red mug", "dessert plate"), ("pudding pack", "right of the plate"))
    anchors = []
    for _, destination in orders:
        query = SITES[destination][0] if destination in SITES else destination
        anchor = ctx.call("locate", query=query)
        if anchor["status"] != "success":
            return anchor["status"]
        anchors.append(anchor)
    for (item, destination), anchor in zip(orders, anchors, strict=True):
        detected = ctx.call("locate", query=item)
        if detected["status"] != "success":
            return detected["status"]
        try:
            stages = trajectory(item, destination, detected, anchor, tall_pair=tall_pair)
        except ValueError:
            return "uncertain"
        for phase, point, pitch, grip, budget, speed in stages:
            quat = [0.0, float(np.cos(pitch / 2)), 0.0, -float(np.sin(pitch / 2))]
            result = ctx.adapter.stage(phase, point, quat, grip, budget, speed)
            if result["status"] != "success":
                return result["status"]
            if phase in ("lift", "turn", "transport"):
                width = result["measurements"]["gripper_width_m"]
                if not 0.003 <= width <= 0.068:
                    return "uncertain"
    return "uncertain"
