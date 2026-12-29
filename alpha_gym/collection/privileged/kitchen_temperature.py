"""Private hinge hypotheses for changing temperature with the flow lever raised."""

from __future__ import annotations

import math
from itertools import product

import numpy as np

from ..harness.adapters.kitchen_temperature import GOAL, offsets, target

TASK = (GOAL, "handle_temp_joint", "mixer")


def direction(instruction, angle):
    desired = target(instruction)
    if desired == "hot" and angle < -0.10 or desired == "cold" and angle > 0.10:
        return desired
    return None


def samples(desired):
    if desired == "cold":
        return product(
            (0.043, 0.048, 0.037, 0.055),
            (-1.22, -1.48, -0.85, -0.5),
            (math.pi / 2, 0.0, -math.pi / 2),
            (-0.032, -0.042, -0.023),
            (0.0,),
        )
    if desired != "hot":
        raise ValueError("unknown_temperature")
    return product(
        (0.031, 0.027, 0.024, 0.04),
        (-0.32, -0.24, -0.5, -0.68, -0.87, -1.06),
        (0.0, math.pi / 2, -math.pi / 2),
        (-0.020, -0.025, -0.030),
        (0.65, 0.75, 0.90, 0.55),
    )


def stroke(pivot, angle, desired, radius, pitch, yaw, lateral):
    contact = pivot + [0, lateral, radius]
    for dx, dy, dz, budget in offsets(desired):
        pushing = dx < 0 if desired == "hot" else dx > 0
        # The first two near-side waypoints approach from outside the
        # contact region. Advance only the detached temperature joint.
        turn = np.clip(-dx / radius, -0.39, 0.39) if pushing and abs(dy) < 0.02 else angle
        yield (contact + [dx, dy, dz]).tolist(), pitch, yaw, budget, float(turn)
