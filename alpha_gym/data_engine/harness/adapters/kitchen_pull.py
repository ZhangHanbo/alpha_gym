"""Open a bottom-hinged door from its visible horizontal handle.

Work in the PandaOmron arm frame. The two controllers share contact
kinematics, never a measurement, grasp choice, plan instance or trace.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

GOALS = ("oven_open", "dishwasher_open")
LENGTHS = {"oven_open": 23, "dishwasher_open": 22}


@dataclass(frozen=True)
class Phase:
    position: list[float]
    pitch: float
    yaw: float
    steps: int
    joint_position: float
    closed: bool
    name: str
    hold: bool = False


def estimate(cloud, goal):
    """Find a long front ridge and the approximately planar door behind it."""
    if goal not in GOALS:
        raise ValueError("unknown_handle_goal")
    fits = []
    for sign in (1, -1):
        try:
            fits.append(_side(cloud, goal == "oven_open", sign))
        except ValueError:
            continue
    if len(fits) != 1:
        raise ValueError("ambiguous_handle" if fits else "handle_not_visible")
    return fits[0]


def _side(cloud, oven, sign):
    x, y, z = cloud.T
    y = sign * y
    roi = (abs(y - 0.45) < 0.107) & (z > (0.047 if oven else -0.079)) & (z < (0.229 if oven else 0.182))
    roi &= (x > (0.22 if oven else 0.18)) & (x < (0.50 if oven else 0.44))
    x, y, z = cloud[roi].T
    y = sign * y
    if len(x) < 50:
        raise ValueError("handle_not_visible")
    front = float(np.quantile(x, 0.025))
    support = abs(x - front) < 0.006
    if support.sum() < 36 or np.ptp(y[support]) < 0.076:
        raise ValueError("short_handle")
    low, high = np.quantile(z[support], [0.015, 0.985])
    if not 0.007 < high - low < 0.079:
        raise ValueError("not_a_horizontal_handle")
    face = x[(x > front + 0.013) & (x < front + 0.094)]
    if len(face) < 27:
        raise ValueError("missing_panel")
    counts, bins = np.histogram(face, bins=24, range=(front + 0.012, front + 0.096))
    peak = bins[np.argmax(counts)] + 0.00175
    surface = face[abs(face - peak) < 0.004]
    if len(surface) < 22:
        raise ValueError("insufficient_panel_support")
    panel = float(np.median(surface))
    gap = panel - front
    # The exposed profile distinguishes a thin rail, a round bar, and
    # a recessed handle. Estimate centres behind the outermost returns.
    rounded = high - low < 0.033 and gap > 0.038 and low > 0.088
    lateral = sign * float(np.clip(0.45, *np.quantile(y[support], [0.30, 0.70])))
    if oven:
        deep = gap > 0.06
        half = 0.016 if rounded and front < 0.31 else 0.005
        height = float((high + low) / 2) - (0.008 if half > 0.01 else 0.002)
        radius = 0.485 if deep else (0.437 if gap > 0.04 else 0.368)
    else:
        half = 0.014 if rounded else (0.010 if high - low < 0.022 else 0.006)
        height = float((high + low) / 2) - (0.005 if rounded else 0.002)
        radius = 0.731 if height > 0.092 else (0.655 if height > 0.04 else 0.615)
    return dict(
        status="success",
        method="horizontal_handle_v1",
        frame="robot_base",
        position=[front + half, lateral, height],
        pivot=[panel, lateral, height - radius],
    )


def arc(
    goal, pivot, handle, *, start=0.0, stop=None, pitch=-math.pi / 2, yaw=math.pi / 2, depth=0.003, tilt=None
):
    """Align, pinch and follow the handle. Transfer to a push on large oven doors."""
    if goal not in GOALS:
        raise ValueError("unknown_handle_goal")
    oven = goal == "oven_open"
    if stop is None:
        stop = 1.15 if oven else 0.624
    if tilt is None:
        tilt = 1.0 if oven else 0.67
    x, y, z = handle
    x += depth
    r = z - pivot[2]
    off = x - pivot[0]
    yield Phase(
        [0.30, math.copysign(0.18, y), 0.50], -0.85, 0.0, 27 if oven else 65, start, False, "clearance"
    )
    yield Phase([x - 0.10, y, z - 0.015], pitch, yaw, 37 if oven else 70, start, False, "approach")
    yield Phase([x, y, z], pitch, yaw, 21 if oven else 45, start, False, "align")
    yield Phase([x, y, z], pitch, yaw, 14 if oven else 20, start, True, "grasp", True)
    sweep = 0.50 if oven else stop
    for angle in np.linspace(start, sweep, 8 if oven else 19)[1:]:
        px = pivot[0] + off * math.cos(angle) - r * math.sin(angle)
        pz = pivot[2] + r * math.cos(angle) + off * math.sin(angle)
        yield Phase([px, y, pz], pitch - tilt * angle, yaw, 7 if oven else 13, angle, True, "pull")
    if not oven:
        return
    # Avoid the wrist singularity that would result from holding a
    # rotating oven handle through the full drop. Re-contact from above.
    yield Phase([px, y, pz], pitch - tilt * sweep, yaw, 9, sweep, False, "release", True)
    yield Phase([px - 0.06, y, pz - 0.023], pitch - tilt * sweep, yaw, 10, sweep, False, "retreat")
    yield Phase([px - 0.067, y, z + 0.17], -0.45, yaw, 29, sweep, True, "clearance")
    press_x = pivot[0] - 0.18
    yield Phase([press_x, y, z + 0.15], 0.24, yaw, 25, sweep, True, "approach")
    for angle in np.linspace(sweep, stop, 7):
        h = pivot[2] + (0.18 * math.cos(angle) + 0.055) / math.sin(angle)
        yield Phase([press_x, y, min(z + 0.09, h)], 0.24, yaw, 8, angle, True, "push")
    # Limit the final press to the fingertip contact band on the predicted
    # panel. A target near the hinge can drive the wrist through a short door.
    yield Phase([press_x, y, h - 0.028], 0.24, yaw, 10, stop, True, "push")


def perform(ctx, goal, measurement):
    if measurement.get("method") != "horizontal_handle_v1":
        return "refused"
    yaw = math.copysign(math.pi / 2, measurement["position"][1])
    return track(ctx, arc(goal, measurement["pivot"], measurement["position"], yaw=yaw))


def track(ctx, phases):
    """Bound tracking error using public pose and finger feedback on each leg."""
    measured = None
    for phase in phases:
        target = phase.position.copy()
        if measured is not None and phase.name == "push":
            # Limit each downward command relative to the achieved height.
            # The panel can lag the predicted arc under load.
            target[2] = max(target[2], measured[2] - 0.065)
        lifting = phase.name == "clearance" and phase.closed
        receipt = ctx.call(
            "move_to_pose",
            position=target,
            pitch=phase.pitch,
            yaw=phase.yaw,
            steps=42 if lifting else phase.steps,
            closed=phase.closed,
            settle=phase.hold,
            tolerance=0.004,
        )
        measured = receipt.get("position")
        if phase.name == "grasp":
            # An empty pinch rules out a supported rail. Non-zero width
            # alone cannot establish a grasp or successful opening.
            if not 0.007 <= receipt.get("gripper_width_m", 0) <= 0.072:
                return "uncertain"
        if receipt["status"] == "success":
            continue
        # A contact-constrained servo can stop short at a keyframe.
        # Continue only while the tracking error stays bounded.
        limit = {"align": 0.024, "grasp": 0.024, "pull": 0.085, "push": 0.16, "clearance": 0.17}.get(
            phase.name, 0.10
        )
        if (
            receipt.get("reason") != "pose_not_reached"
            or receipt["position_error_m"] > limit
            or receipt["rotation_error_rad"] > 0.75
        ):
            return receipt["status"]
    return "uncertain"
