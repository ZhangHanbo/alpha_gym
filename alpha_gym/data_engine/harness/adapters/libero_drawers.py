"""Public visual drawer policies. No fixture handles, task IDs or reset state."""

from __future__ import annotations

import re
from typing import NamedTuple

import numpy as np

from .libero_setting import _point

_MOVE = "move_to_pose"
_GRIP = "set_gripper"
_PICK = (_MOVE, _MOVE, _GRIP, _MOVE, _MOVE, _MOVE, _GRIP, _MOVE)
_CLOSE = (_MOVE,) * 3
_OPEN = (_MOVE, _MOVE, _MOVE, _GRIP, _MOVE, _GRIP, _MOVE, _MOVE)
_TWO = ("locate", "locate")
PATHS = {
    "drawer_close": ("locate", *_CLOSE),
    "drawer_store": (*_TWO, *_PICK),
    "drawer_tip": (*_TWO, *_PICK[:5], _MOVE, *_PICK[5:]),
    "drawer_store_close": (*_TWO, *_PICK, *_CLOSE),
    "drawer_tip_close": (*_TWO, *_PICK[:5], _MOVE, *_PICK[5:], *_CLOSE),
    "drawer_open_store": (*_TWO, *_OPEN, "locate", _MOVE, *_PICK[:4], _MOVE, *_PICK[4:]),
    "drawer_change": ("locate", *_CLOSE, _MOVE, "locate", *_OPEN),
    "drawer_close_top": (*_TWO, *_CLOSE, _MOVE, "locate", *_PICK),
}
_ITEMS = {
    "black bowl": "drawer bowl",
    "bottle": "drawer wine",
    "wine bottle": "drawer wine",
    "ketchup": "drawer ketchup",
    "butter at the back": "rear butter",
    "butter at the front": "front butter",
    "chocolate pudding": "drawer pudding",
}
QUERIES = frozenset(
    {
        "flush top drawer",
        "extended top drawer",
        "extended bottom drawer",
        "drawer cheese",
        *_ITEMS.values(),
    }
)


class Intent(NamedTuple):
    goal: str
    level: str
    item: str = ""


def requested(instruction):
    text = " ".join(instruction.lower().strip().rstrip(".").split())
    if text == "close the bottom drawer of the cabinet and open the top drawer":
        return Intent("drawer_change", "bottom")
    if text == "close the top drawer of the cabinet and put the black bowl on top of it":
        return Intent("drawer_close_top", "top", "drawer bowl")
    if text == "open the top layer of the drawer and put the cream cheese inside":
        return Intent("drawer_open_store", "top", "drawer cheese")
    if text == "open the top drawer of the cabinet and put the bowl in it":
        return Intent("drawer_open_store", "top", "drawer bowl")
    if closing := re.fullmatch(r"close the (top|bottom) drawer of the cabinet", text):
        return Intent("drawer_close", closing[1])
    insert = re.fullmatch(
        r"put (?:the )?(.+?) (?:in|inside) (?:the )?(top|bottom) drawer(?: of the cabinet)?( and close it)?",
        text,
    )
    if not insert or insert[1] not in _ITEMS:
        return None
    query = _ITEMS[insert[1]]
    if query == "drawer bowl" and insert[2] == "top":
        return None  # Existing policy checks whether access is already open.
    close = bool(insert[3])
    tip = query == "drawer ketchup" or (query == "drawer wine" and close)
    goal = "drawer_tip" if tip else "drawer_store"
    return Intent(goal + ("_close" if close else ""), insert[2], query)


def plan(intent):
    level = intent.level
    action = [f"Locate the {level} drawer handle and identify the opening direction."]
    if intent.goal == "drawer_open_store":
        action += ["Grasp the handle, pull the drawer outward and check the visible opening."]
    if intent.item and intent.goal != "drawer_close_top":
        item = {
            "drawer bowl": "black bowl",
            "drawer wine": "bottle",
            "drawer pudding": "chocolate pudding",
            "drawer cheese": "cream cheese",
            "drawer ketchup": "ketchup",
        }.get(intent.item, intent.item)
        action += [
            f"Locate the {item}, pick it up and lift it clear of the front panel.",
            "Lower it into the opening and withdraw the fingers.",
        ]
    if "close" in intent.goal or intent.goal == "drawer_change":
        action += [f"Push the {level} drawer inward and move clear of the handle."]
    if intent.goal == "drawer_close_top":
        action += ["Check that the drawer is closed and place the black bowl on the cabinet."]
    if intent.goal == "drawer_change":
        action += ["Locate the top handle and pull it outward without reopening the bottom drawer."]
    return action


def _direction(result):
    axis = np.asarray(result.get("direction"), dtype=float)
    if (
        axis.shape != (3,)
        or not np.isfinite(axis).all()
        or abs(np.linalg.norm(axis) - 1) > 0.005
        or abs(axis[1]) < 0.97
        or abs(axis[2]) > 0.01
    ):
        raise ValueError("unobserved_drawer_axis")
    return axis


class _MissingAnchor(Exception):
    """The observation does not establish the requested location or direction."""


def _anchor(seen, *, handle=False):
    try:
        point = _point(seen)
        return (point, _direction(seen)) if handle else point
    except (TypeError, ValueError) as exc:
        raise _MissingAnchor from exc


def _hand(pitch=0.0, yaw=0.0):
    from scipy.spatial.transform import Rotation as R  # type: ignore[import-untyped]

    frame = R.from_euler("x", pitch) * R.from_euler("z", yaw) * R.from_euler("x", np.pi)
    return np.roll(frame.as_quat(), 1).tolist()


def closing(level, handle, axis, *, side=False):
    low = level == "bottom"
    hand = _hand(float(axis[1]) * (0.78 if low else 1.02), np.pi / 2 if low else 0.0)
    entry = handle - axis * (0.044 if low else 0.085)
    if low:
        entry[2] += 0.011
        if side:
            entry[0] -= 0.049
    target = entry + axis * (0.193 if low else 0.244)
    return hand, entry, target


def _close(adapter, level, handle, axis, *, side, withdraw):
    hand, entry, target = closing(level, handle, axis, side=side)
    for stage, point, speed in (
        ("approach", entry + [0, 0, 0.156], 0.04),
        ("lower", entry, 0.04),
        ("push", target, 0.034),
    ):
        result = adapter.stage(stage, point, hand, "closed", 55, speed)
        if result["status"] != "success":
            # A mechanical stop may be reached before the motion target.
            # Only proceed to a fresh visual check if contact was near the stop.
            if not (
                withdraw
                and stage == "push"
                and result.get("reason") == "tracking_error"
                and result.get("measurements", {}).get("distance_m", 1) < 0.065
            ):
                return result["status"]
    if withdraw:
        return adapter.stage("withdraw", entry + [0, 0, 0.117], hand, "closed", 55, 0.035)["status"]
    return "uncertain"


def _open(adapter, handle, axis, *, travel=0.149):
    if axis[1] > 0:
        from scipy.spatial.transform import Rotation as R

        # Shift the wrist toward the free end of the handle, away from the rack.
        handle = handle + [0.018, 0.0, 0.0]
        orientation = R.from_euler("z", -0.36) * R.from_euler("x", -np.pi / 2 - 0.46)
        hand = np.roll(orientation.as_quat(), 1).tolist()
    else:
        hand = _hand(-np.pi / 2)
    for name, delta, z, grip, count, speed in (
        ("orient", 0.133, 0.061, "open", 50, 0.05),
        ("align", 0.054, 0.0, "open", 45, 0.05),
        ("approach", -0.005, 0.0, "open", 45, 0.038),
        ("grasp", None, 0.0, "closed", 10, 0.0),
        ("pull", travel, 0.0, "closed", 60, 0.032),
        ("release", None, 0.0, "open", 14, 0.0),
        ("retreat", 0.26, 0.04, "open", 50, 0.05),
        ("clear_view", 0.26, 0.16, "open", 50, 0.05),
    ):
        point = (
            None
            if delta is None
            else handle - axis * delta + [(-0.19 if name == "clear_view" else 0.0), 0.0, z]
        )
        result = adapter.stage(name, point, hand, grip, count, speed)
        if result["status"] != "success":
            return result["status"]
    return "success"


def _insert(adapter, intent, source, handle, axis):
    bowl = intent.item == "drawer bowl"
    bottle = intent.item == "drawer wine"
    tilt = "tip" in intent.goal
    height = {"drawer wine": 0.129, "drawer ketchup": 0.053, "drawer bowl": 0.029}.get(intent.item, 0.004)
    offset = np.array([-0.046 if bowl else 0.0, 0.0, height])
    pulled = intent.goal == "drawer_open_store"
    grip = source + offset
    hand = _hand(-0.32 if pulled and bowl else 0.0, np.pi / 2 if bowl or tilt else 0.0)
    landing = handle + axis * (0.085 if bowl else 0.095) + offset
    landing[2] = handle[2] + (0.066 if bowl else 0.143 if bottle else 0.016)
    if intent.goal == "drawer_close_top":
        landing = handle + axis * 0.105 + offset + [0.0, 0.0, 0.065]
    if tilt and bottle:
        # Make room for the bottle to tip toward the opposite corner.
        # A horizontal wrist above the opening exceeds the arm's reach.
        landing = handle - axis * 0.036 + [0.0, 0.0, 0.085]
    elif tilt:
        landing[2] = handle[2] + 0.161
    clearance = 0.073 if intent.goal == "drawer_close_top" or pulled else 0.132
    over = max(landing[2] + clearance, grip[2] + 0.135)
    stages = [
        ("hover", grip + [0, 0, 0.124], hand, "open", 55, 0.05 if pulled else 0.04),
        ("lower", grip, hand, "open", 55, 0.035 if pulled else 0.024),
        ("grasp", None, hand, "closed", 12 if pulled else 18, 0.0),
        ("lift", np.r_[grip[:2], over], hand, "closed", 55, 0.05 if pulled else 0.025),
        ("transport", np.r_[landing[:2], over], hand, "closed", 55, 0.05 if pulled else 0.033),
    ]
    if pulled:
        # Keep the palm and the rim out of the extended handle's sweep.
        clear = grip + [0.0, 0.039 if bowl else 0.0, 0.115]
        high = clear + [0.0, 0.0, 0.130]
        stages[0:1] = [("approach", high, hand, "open", 54, 0.05), ("align", clear, hand, "open", 32, 0.05)]
        stages[4:5] = [("lift", clear, hand, "closed", 38, 0.034), ("lift", high, hand, "closed", 32, 0.05)]
    if tilt and bottle:
        from scipy.spatial.transform import Rotation as R

        turn = R.from_euler("y", 0.42) * R.from_quat(np.roll(hand, -1))
        hand = np.roll(turn.as_quat(), 1).tolist()
        landing = handle + axis * 0.074 + [-0.033, 0.0, 0.134]
        stages.append(("rotate", landing + [0, 0, 0.032], hand, "closed", 55, 0.031))
    elif tilt:
        landing -= axis * 0.041
        landing[2] = handle[2] + 0.083
        hand = _hand(float(axis[1]) * 1.26, np.pi / 2)
        stages.append(("rotate", landing + [0, 0, 0.05], hand, "closed", 55, 0.031))
    stages.extend(
        [
            ("descend", landing, hand, "closed", 55, 0.021),
            ("release", None, hand, "open", 12, 0.0),
            ("retreat", np.r_[landing[:2], over], hand, "open", 55, 0.04),
        ]
    )
    for args in stages:
        result = adapter.stage(*args)
        if result["status"] != "success":
            return result["status"]
    return "success"


def execute(ctx, goal):
    intent = requested(ctx.obs["instruction"])
    if not intent or intent.goal != goal:
        return "unsupported"
    initial = "flush top drawer" if goal == "drawer_open_store" else f"extended {intent.level} drawer"
    seen = ctx.call("locate", query=initial)
    if seen["status"] != "success":
        return seen["status"]
    try:
        handle, axis = _anchor(seen, handle=True)
        if intent.item:
            payload = ctx.call("locate", query=intent.item)
            if payload["status"] != "success":
                return payload["status"]
            source = _anchor(payload)
        if goal in {"drawer_change", "drawer_close_top"}:
            result = _close(ctx.adapter, intent.level, handle, axis, side=True, withdraw=True)
            if result != "success":
                return result
            found = ctx.call("locate", query="flush top drawer")
            if found["status"] != "success":
                return found["status"]
            top, direction = _anchor(found, handle=True)
            if np.dot(axis, direction) < 0.98 or (top - handle) @ axis < 0.11:
                return "uncertain"
            handle = top
        if goal in {"drawer_open_store", "drawer_change"}:
            result = _open(ctx.adapter, handle, axis)
            if result != "success":
                return result
            if goal == "drawer_change":
                return "uncertain"
            found = ctx.call("locate", query="extended top drawer")
            if found["status"] != "success":
                return found["status"]
            moved, direction = _anchor(found, handle=True)
            if (handle - moved) @ axis < 0.095 or np.dot(axis, direction) < 0.98:
                return "uncertain"
            handle = moved
        if intent.item:
            result = _insert(ctx.adapter, intent, source, handle, axis)
            if result != "success":
                return result
        if goal in {"drawer_close", "drawer_store_close", "drawer_tip_close"}:
            return _close(ctx.adapter, intent.level, handle, axis, side=not intent.item, withdraw=False)
        # Only the native evaluator can terminate a successful episode.
        return "uncertain"
    except _MissingAnchor:
        return "uncertain"
