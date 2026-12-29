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


def route():
    for item, end in zip(ITEMS, BINS, strict=True):
        for source, target in pairwise((item, *STATIONS, end)):
            yield item, source, target
