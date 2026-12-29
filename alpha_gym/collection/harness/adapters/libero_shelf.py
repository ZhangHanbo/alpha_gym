"""Shelve books with a visual pinch and an opening-specific insertion."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .libero_drawers import _hand
from .libero_setting import _point

QUERIES = ("left yellow book", "right yellow book", "two level shelf")
_MOVE = "move_to_pose"
_GRIP = "set_gripper"
_PICK = ("locate", "locate", _MOVE, _MOVE, _GRIP, _MOVE)
PATHS = {
    "shelf_top": (*_PICK, _MOVE, _MOVE, _MOVE, _GRIP, _MOVE),
    "shelf_insert": (*_PICK, _MOVE, _MOVE, _MOVE, _GRIP, _MOVE, _MOVE),
    "shelf_slide": (*_PICK, _MOVE, _MOVE, _GRIP, _MOVE, _MOVE, _GRIP, _MOVE, _MOVE),
}


class Intent(NamedTuple):
    goal: str
    book: str


_REQUESTS = {
    "in the middle and place it on the cabinet shelf": Intent("shelf_insert", "black book"),
    "on the left and place it on top of the shelf": Intent("shelf_top", "left yellow book"),
    "on the right and place it on the cabinet shelf": Intent("shelf_insert", "right yellow book"),
    "on the right and place it under the cabinet shelf": Intent("shelf_slide", "right yellow book"),
}


def requested(instruction):
    text = " ".join(instruction.lower().strip().rstrip(".").split())
    prefix = "pick up the book "
    return _REQUESTS.get(text[len(prefix) :]) if text.startswith(prefix) else None


def _axis(estimate):
    axis = np.asarray(estimate.get("direction"), dtype=float)
    if (
        axis.shape != (3,)
        or not np.isfinite(axis).all()
        or abs(axis[2]) > 0.05
        or abs(np.linalg.norm(axis) - 1) > 0.05
        or axis[1] < 0.40
    ):
        raise ValueError("uncertain_orientation")
    return axis


def trajectory(request, book, shelf):
    origin, top = _point(book), _point(shelf)
    if (
        _axis(shelf)[1] < 0.995
        or not 0.115 < top[2] - origin[2] < 0.173
        or not 0.20 < top[1] - origin[1] < 0.65
    ):
        raise ValueError("uncertain_shelf")
    axis = _axis(book)
    pinch = origin + [0, 0, 0.034]
    yaw = np.arctan2(-axis[0], axis[1])
    cruise = top[2] + 0.116
    hand = _hand(yaw=yaw)
    yield "approach", pinch + [0, 0, 0.125], hand, "open", 0.030
    yield "descend", pinch, hand, "open", 0.018
    yield "pinch", None, hand, "closed", 0.0
    yield "lift", np.r_[pinch[:2], cruise], hand, "closed", 0.028
    if request.goal == "shelf_top":
        # Cross the line of books before extending over the top board.
        hand = _hand()
        yield "cross", top + [0, -0.273, 0.161], hand, "closed", 0.028
        yield "carry", top + [0, 0, 0.192], hand, "closed", 0.028
        yield "lower", top + [0, 0, 0.129], hand, "closed", 0.018
        yield "release", None, hand, "open", 0.0
        yield "retreat", top + [0, 0, 0.202], hand, "open", 0.024
        return
    low = request.goal == "shelf_slide"
    offset = -0.095 if low or request.book == "black book" else -0.055
    entry = top + [offset, -0.230, -0.118 if low else -0.051]
    yield "turn", np.r_[entry[:2], cruise], _hand(0.84), "closed", 0.028
    if low:
        # The hand cannot enter the lower slot. Lay the book flat, slide
        # the lower finger out, then press the exposed spine from behind.
        edge = entry + [0, 0.026, 0]
        push = edge + [0, -0.155, -0.074]
        yield "lower", edge, _hand(1.15), "closed", 0.018
        yield "release", None, _hand(1.15), "open", 0.0
        yield "withdraw", edge + [0, -0.099, 0.028], _hand(1.15), "open", 0.023
        yield "retreat", edge + [0, -0.115, 0.135], _hand(0.65), "open", 0.025
        yield "squeeze", None, _hand(0.65), "closed", 0.0
        yield "ready", push, _hand(), "closed", 0.025
        yield "push", push + [0, 0.205, 0], _hand(), "closed", 0.014
    else:
        hand = _hand(1.16)
        yield "lower", entry, hand, "closed", 0.019
        yield "insert", entry + [0, 0.150, 0], hand, "closed", 0.017
        yield "release", None, hand, "open", 0.0
        yield "withdraw", entry, hand, "open", 0.017
        yield "retreat", np.r_[entry[:2], cruise], _hand(0.65), "open", 0.026


def execute(ctx, goal):
    request = requested(ctx.obs["instruction"])
    if not request or request.goal != goal:
        return "unsupported"
    book = ctx.call("locate", query=request.book)
    if book["status"] != "success":
        return book["status"]
    shelf = ctx.call("locate", query="two level shelf")
    if shelf["status"] != "success":
        return shelf["status"]
    try:
        steps = tuple(trajectory(request, book, shelf))
    except ValueError:
        return "uncertain"
    for phase, position, orientation, grip, speed in steps:
        result = ctx.adapter.stage(
            phase, position, orientation, grip, 60 if position is not None else 14, speed
        )
        if result["status"] != "success":
            return result["status"]
        if phase in ("pinch", "lift"):
            width = result["measurements"]["gripper_width_m"]
            if not 0.010 < width < 0.05:
                return "uncertain"
    return "uncertain"
