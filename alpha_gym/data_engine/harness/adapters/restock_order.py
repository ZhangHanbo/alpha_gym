"""Language and symbolic ordering of the kitchen packing request."""

from __future__ import annotations

from itertools import pairwise

ITEMS = ("first", "second", "third")
STATIONS = ("red", "green", "blue", "yellow", "cyan", "purple")
BINS = ("near", "middle", "far")
ORDER = (
    "Pack the three orange spice jars in order from nearest to farthest from the robot base. "
    "Release each jar on red, green, blue, yellow, cyan and purple in sequence, then on the "
    "opposite white square in the same order. "
)


# Shift every grasp waypoint equally so that moving the hand away from the
# neighbouring lids does not raise the jar above its intended release point.
JAR_SITE_RAISE_M = 0.006
CLEAR_POSITION = (0.28, 0.0, 0.405)


def push_interval(center: float, width: float) -> tuple[float, float]:
    """Stay clear of the panel edge even when only a narrow strip is visible."""
    if not 0.15 < width < 0.95:
        raise ValueError("drawer_ambiguous")
    margin = min(0.115, 0.46 * width)
    return center - width / 2 + margin, center + width / 2 - margin


def push_reach(side: int, back: float, *, rgb: bool) -> float:
    """Preferred base-frame Y. A far push to the right needs more elbow clearance."""
    if side < 0:
        return -0.36 if back > 0.72 else -0.455
    # On the left, a push near the inner corner folds link 5 into the
    # board. Prefer an outboard line in the middle of the reachable span.
    # Taper towards the inboard line at either end of the forearm workspace.
    inner = 0.35 if rgb else 0.31
    weight = max(0.0, min(1.0, (back - 0.49) / 0.06, (0.71 - back) / 0.06))
    return inner + (0.44 - inner) * weight


def route():
    for item, end in zip(ITEMS, BINS, strict=True):
        for source, target in pairwise((item, *STATIONS, end)):
            yield item, source, target
