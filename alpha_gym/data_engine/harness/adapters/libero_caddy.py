"""Servo an upright book into the requested desk organizer compartment."""

from __future__ import annotations

import re

import numpy as np

from .libero_setting import GRASPS, _point

COMPARTMENTS = {
    "front": (0.033, 0.0, 0.075),
    "left": (-0.006, -0.145, 0.120),
    "right": (-0.006, 0.144, 0.120),
    "back": (-0.034, 0.001, 0.120),
}
PATH = (
    "locate",
    "locate",
    "move_to_pose",
    "move_to_pose",
    "set_gripper",
    *("move_to_pose",) * 4,
    "set_gripper",
    "move_to_pose",
)


def requested(instruction):
    text = " ".join(instruction.lower().split()).rstrip(".")
    match = re.fullmatch(
        r"pick up the book and place (?:it )?in (?:the )?"
        r"(front|left|right|back) compartment(?: of the caddy)?",
        text,
    )
    return match[1] if match else None


def vessel(instruction):
    text = " ".join(instruction.lower().strip().rstrip(".").split())
    for item, query in (("cup", "yellow and white mug"), ("black bowl", "black desk bowl")):
        if text == f"pick up the {item} and place it in the back compartment of the caddy":
            return query
    return None


def _rim_path(query, item, caddy):
    source = _point(item)
    dest = _point(caddy)
    if abs(source[2] - dest[2]) > 0.02 or np.linalg.norm(source - dest) < 0.12:
        raise ValueError("ambiguous_vessel")
    dy, height, center = (0.047, 0.030, 0.0) if query == "black desk bowl" else GRASPS[query]
    grip = source + [0, dy, height]
    # A round body overlaps the low central divider. Bias the centre toward
    # its near edge while leaving clearance for the rear wall.
    target = dest + [-0.022, dy - center, 0.148 + height]
    cruise = dest[2] + 0.30 + height
    via = np.r_[(grip[:2] + target[:2]) * 0.5, cruise]
    above = np.r_[target[:2], cruise]
    return (
        ("approach", grip + [0, 0, 0.12], "open", 60, 0.033),
        ("descend", grip, "open", 60, 0.021),
        ("pinch", None, "closed", 13, 0.0),
        ("lift", np.r_[grip[:2], cruise], "closed", 60, 0.030),
        ("turn", via, "closed", 60, 0.029),
        ("transport", above, "closed", 60, 0.033),
        ("lower", target, "closed", 60, 0.018),
        ("release", None, "open", 15, 0.0),
        ("retreat", above, "open", 60, 0.035),
    )


def stow_vessel(ctx):
    query = vessel(ctx.obs["instruction"])
    if not query:
        return "unsupported"
    item = ctx.call("locate", query=query)
    if item["status"] != "success":
        return item["status"]
    caddy = ctx.call("locate", query="desk caddy")
    if caddy["status"] != "success":
        return caddy["status"]
    try:
        steps = _rim_path(query, item, caddy)
    except ValueError:
        return "uncertain"
    for phase, pos, grip, budget, speed in steps:
        pitch = 0.0 if phase in ("approach", "descend", "pinch", "lift") else 0.10
        quat = [0.0, float(np.cos(pitch / 2)), 0.0, -float(np.sin(pitch / 2))]
        result = ctx.adapter.stage(phase, pos, quat, grip, budget, speed)
        if result["status"] != "success":
            return result["status"]
        if (
            phase in ("lift", "turn", "transport")
            and not 0.002 <= result["measurements"]["gripper_width_m"] <= 0.068
        ):
            return "uncertain"
    return "uncertain"


def trajectory(book, caddy, slot):
    center, organizer = np.asarray(book.get("position"), float), np.asarray(caddy.get("position"), float)
    axis = np.asarray(book.get("direction"), float)
    if (
        slot not in COMPARTMENTS
        or any(v.shape != (3,) or not np.isfinite(v).all() for v in (center, organizer, axis))
        or not 0.99 < np.linalg.norm(axis) < 1.01
        or not 0.045 < center[2] - organizer[2] < 0.085
        or abs(axis[2]) > 0.10
    ):
        raise ValueError("upright_book_required")
    yaw = (np.arctan2(-axis[0], axis[1]) + np.pi / 2) % np.pi - np.pi / 2
    end = -np.pi / 2 if yaw <= 0 else np.pi / 2
    dx, dy, z = COMPARTMENTS[slot]
    grip = center + [0.0, 0.0, 0.036]
    above = organizer[2] + 0.316
    target = organizer + [dx, dy, 0.104 + z]
    return (
        ("approach", grip + [0.0, 0.0, 0.110], yaw, "open", 60, 0.037),
        ("descend", grip, yaw, "open", 46, 0.022),
        ("pinch", None, yaw, "closed", 12, 0.0),
        ("lift", np.r_[grip[:2], above], yaw, "closed", 60, 0.029),
        ("turn", np.r_[grip[:2], above], end, "closed", 60, 0.030),
        ("transport", np.r_[target[:2], above], end, "closed", 60, 0.036),
        ("lower", target, end, "closed", 60, 0.017),
        ("release", None, end, "open", 13, 0.0),
        ("retreat", np.r_[target[:2], above], end, "open", 60, 0.032),
    )


def stow(ctx):
    slot = requested(ctx.obs["instruction"])
    if not slot:
        return "unsupported"
    book = ctx.call("locate", query="black book")
    if book["status"] != "success":
        return book["status"]
    caddy = ctx.call("locate", query="desk caddy")
    if caddy["status"] != "success":
        return caddy["status"]
    try:
        steps = trajectory(book, caddy, slot)
    except ValueError:
        return "uncertain"
    for phase, point, yaw, grip, budget, speed in steps:
        quaternion = [0.0, float(np.cos(0.5 * yaw)), float(np.sin(0.5 * yaw)), 0.0]
        result = ctx.adapter.stage(phase, point, quaternion, grip, budget, speed)
        if result["status"] != "success":
            return result["status"]
        if phase in ("lift", "turn", "transport") and result["measurements"]["gripper_width_m"] < 0.01:
            return "uncertain"
    return "uncertain"
