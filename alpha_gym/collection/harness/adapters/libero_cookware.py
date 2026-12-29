"""RGB-guided cookware manipulation, with a closed-loop burner and separate shelf entries."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import libero_stove
from .libero_setting import _point

_MOVE = "move_to_pose"
_GRIP = "set_gripper"
_PICK = (_MOVE, _MOVE, _GRIP, _MOVE, _MOVE, _MOVE, _GRIP, _MOVE)
_TWO = ("locate", "locate")
_SHELF = (*_TWO, *_PICK[:6], _MOVE, *_PICK[6:])
PATHS = {
    "burner_place": (*_TWO, *_PICK),
    "burner_start_place": (*_TWO, *libero_stove.PATH[1:], _GRIP, _MOVE, *_PICK),
    "burner_pair": (*_TWO, "locate", *_PICK, *_PICK),
    "pan_shelf_top": (*_TWO, *_PICK),
    "pan_shelf_middle": _SHELF,
    "pan_shelf_bottom": _SHELF,
}
PAN = "frying pan"
KNOB = "stove knob"
SHELF = "two level shelf"
PAIR = ("left moka pot", "right moka pot")
QUERIES = frozenset({PAN, "moka pot", *PAIR, SHELF})


class Intent(NamedTuple):
    goal: str
    items: tuple[str, ...]

    @property
    def support(self):
        return SHELF if self.goal.startswith("pan_shelf_") else KNOB


def requested(instruction):
    text = " ".join(instruction.lower().strip().rstrip(".").split())
    if text in ("put both moka pots on the stove", "place both moka pots on stove"):
        return Intent("burner_pair", PAIR)
    if text == "switch stove on and put moka pot on it":
        return Intent("burner_start_place", ("moka pot",))
    for item in ("moka pot", PAN, "pan"):
        if text == f"turn on the stove and put the {item} on it":
            return Intent("burner_start_place", (PAN if item == "pan" else item,))
    for item in ("moka pot", PAN, *PAIR):
        if text == f"put the {item} on the stove":
            return Intent("burner_place", (item,))
    for where, goal in (
        ("on the cabinet shelf", "pan_shelf_middle"),
        ("on top of the cabinet", "pan_shelf_top"),
        ("under the cabinet shelf", "pan_shelf_bottom"),
    ):
        if text == "put the frying pan " + where:
            return Intent(goal, (PAN,))
    return None


def plan(intent):
    result = [f"Locate the {intent.support} and the requested cookware."]
    if intent.goal == "burner_start_place":
        result.append("Turn the stove knob on, release it and move clear.")
    destination = {
        "pan_shelf_top": "the cabinet top",
        "pan_shelf_middle": "the upper opening",
        "pan_shelf_bottom": "the lower opening",
    }.get(intent.goal, "the burner")
    for item in intent.items:
        result.append(f"Grasp the {item} and lift it clear of the worktop.")
        result.append(
            f"Place it on {destination}."
            if destination in ("the burner", "the cabinet top")
            else f"Slide it into {destination}."
        )
    if len(intent.items) > 1:
        result.append("Check that both pots remain on the stove.")
    return result


def _carry(adapter, item, source, anchor, goal, index):
    pan = item == PAN
    offset = np.array([0.0, 0.163, 0.041] if pan else [0.0, -0.066, 0.054])
    q = np.sqrt(0.5)
    hand = [0.0, q, q, 0.0]
    if pan and source[1] < -0.15:
        from scipy.spatial.transform import Rotation as R  # type: ignore[import-untyped]

        # Approach the root of the handle from the worktop's outer edge.
        # This keeps the palm clear of the adjacent pot and its spout.
        offset = np.array([0.0, 0.141, 0.037])
        rotation = R.from_euler("x", 0.5) * R.from_quat(np.roll(hand, -1))
        hand = np.roll(rotation.as_quat(), 1).tolist()
    grip = source + offset
    opening = goal in ("pan_shelf_middle", "pan_shelf_bottom")
    if goal.startswith("pan_shelf_"):
        delta = {
            "pan_shelf_top": [0, 0, 0.045],
            "pan_shelf_middle": [0, 0.038, -0.113],
            "pan_shelf_bottom": [0, 0.038, -0.215],
        }[goal]
        landing = anchor + delta + offset
    else:
        slot = (0.05 if index else -0.05) if goal == "burner_pair" else 0.0
        landing = anchor + [0.15 + slot, 0.0, 0.094 if pan else 0.151] + offset
    target = landing + [0.0, 0.192, 0.0] if opening else landing
    over = max(grip[2] + 0.16, target[2] + 0.105)
    placement_hand = hand
    if goal == "burner_pair" and anchor[0] > -0.04:
        # At the far edge, turn both handles toward the arm and use
        # opposite sides of the burner. Keep the wrist inside reach.
        x = min(0.139, 0.17 - anchor[0]) if index else 0.120
        landing = anchor + [x + offset[1], 0.055 if index else -0.043, 0.125 + offset[2]]
        target = landing
        placement_hand = [0.0, 1.0, 0.0, 0.0]
        over = 1.146
    stages = [
        ("approach", grip + [0, 0, 0.127], "open", 56, 0.045),
        ("lower", grip, "open", 52, 0.028),
        ("grasp", None, "closed", 14, 0.0),
        ("lift", np.r_[grip[:2], over], "closed", 54, 0.031),
        ("transport", np.r_[target[:2], over], "closed", 60, 0.036),
        ("descend", target, "closed", 54, 0.026),
    ]
    if opening:
        stages.append(("insert", landing, "closed", 58, 0.021))
    stages.extend(
        [
            ("release", None, "open", 12, 0.0),
            ("retreat", target if opening else np.r_[landing[:2], over], "open", 54, 0.041),
        ]
    )
    for name, point, state, count, speed in stages:
        if name == "transport":
            hand = placement_hand
        result = adapter.stage(name, point, hand, state, count, speed)
        if result["status"] != "success":
            return result["status"]
    return "success"


def execute(ctx, goal):
    intent = requested(ctx.obs["instruction"])
    if intent is None or intent.goal != goal:
        return "unsupported"
    positions = []
    for query in (*intent.items, intent.support):
        result = ctx.call("locate", query=query)
        if result["status"] != "success":
            return result["status"]
        try:
            positions.append(_point(result))
        except (ValueError, TypeError):
            return "uncertain"
    anchor = positions.pop()
    if len(positions) == 2 and positions[1][1] - positions[0][1] < 0.085:
        return "uncertain"
    if intent.support == SHELF:
        direction = np.asarray(result.get("direction", []))
        if (
            direction.shape != (3,)
            or direction.dtype.kind not in "fiu"
            or not np.isfinite(direction).all()
            or np.linalg.norm(direction - [0, -1, 0]) > 0.05
        ):
            return "uncertain"
    if goal == "burner_start_place":
        status = libero_stove.adjust(ctx, "stove_on", result, release=True)
        if status != "success":
            return status
    for i, (item, source) in enumerate(zip(intent.items, positions, strict=True)):
        status = _carry(ctx.adapter, item, source, anchor, goal, i)
        if status != "success":
            return status
    return "uncertain"
