"""The language of the three-place service request. No placement or identity information."""

from __future__ import annotations

import math
from itertools import pairwise

ORDER = (
    "Set three places. Take the three black bowls from the supply row in order, "
    "starting nearest the robot base. Move each bowl to red, green, blue and yellow "
    "in that order, releasing it at each station. Finish the first bowl on cyan, "
    "the second on violet and the third on the plate."
)
BOWLS = ("first", "second", "third")
CHECKPOINTS = ("red", "green", "blue", "yellow")
FINISH = ("cyan", "violet", "plate")


def route():
    for bowl, target in zip(BOWLS, FINISH, strict=True):
        for source, destination in pairwise((bowl, *CHECKPOINTS, target)):
            yield bowl, source, destination


def between(bowl, source, target):
    return f"{bowl} bowl between {source} and {target}"


def valid_path(result):
    """The public recovery request requires a complete current-view localization."""
    point = result.get("position")
    step = result.get("observation_ref")
    return (
        result.keys() == {"status", "frame", "position", "method", "observation_ref"}
        and result["status"] == "success"
        and result["frame"] == "world"
        and result["method"] == "bowl_on_path"
        and type(step) is int
        and step >= 0
        and isinstance(point, list)
        and len(point) == 3
        and all(type(x) in (float, int) and math.isfinite(x) for x in point)
    )
