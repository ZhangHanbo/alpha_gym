"""Linear drawer motion from a front surface in robot-base coordinates."""

from __future__ import annotations

import math

import numpy as np

from .kitchen_pull import Phase

CLOSE = "fridge_drawer_closed"
QUERY = "fridge drawer front"
LENGTH = 12
OPEN = "fridge_drawer_open"
RIM = "fridge drawer rim"
OPEN_LENGTH = 18
RETREAT = 0.0835


def close_route(position, *, travel=0.47, pitch=-0.23, yaw=0.0, start=None, narrow=False, inset=False):
    """Clear the top edge and push normal to the drawer, with no diagonal entry."""
    x, y, z = position
    start = travel if start is None else start
    if narrow:
        # A tall front leaves less space between the open doors for the wrist.
        # Approach near the centreline, then pitch only after clearing the rim.
        yield Phase([0.16, 0.59 * y, 0.476], -0.10, 0.0, 57, start, True, "clearance")
        clear = max(0.051, x - 0.065) if inset else x - 0.045
        align = max(0.03, x - 0.072) if inset else x - 0.036
        yield Phase([clear, y, 0.397], -0.10, 0.0, 46, start, True, "clearance")
        yield Phase([align, y, z + 0.012], pitch, yaw, 64, start, True, "approach")
    else:
        yield Phase([0.22, y, 0.48], pitch, yaw, 57, start, True, "clearance")
        yield Phase([x - 0.060, y, 0.40], pitch, yaw, 46, start, True, "clearance")
        yield Phase([x - 0.060, y, z], pitch, yaw, 64, start, True, "approach")
    for distance in np.linspace(0.0, travel, LENGTH - 3):
        yield Phase([x - 0.014 + distance, y, z], pitch, yaw, 23, start - distance, True, "push")


def _face(cloud, sign, opening, slope):
    x, y, z = cloud.T
    # Some transparent fronts have an opaque sloping lip. Fit in x,z
    # and report a point measured on the face in the original frame.
    u = x + slope * (z - 0.25)
    start, stop, bins = (0.230, 0.618, 97) if opening else (0.012, 0.228, 54)
    roi = (x > start) & (x < stop) & (y * sign > (0.115 if opening else 0.102)) & (y * sign < 0.370)
    roi &= (z > 0.025) & (z < 0.356) if opening else (z > 0.027) & (z < 0.353)
    if roi.sum() < 180:
        return None
    counts, edges = np.histogram(u[roi], bins=bins, range=(start, stop))
    peak = edges[counts.argmax()] + 0.002
    support = roi & (abs(u - peak) < 0.0045)
    count = int(support.sum())
    if count < (180 if opening else 200):
        return None
    low, high = np.quantile(cloud[support], [0.02, 0.98], axis=0)
    span = high - low
    if opening:
        if span[1] < 0.14 or span[2] < 0.122 or not 0.20 < high[2] < 0.342:
            return None
        height = float(high[2])
        lateral = float(np.quantile(y[support] * sign, 0.38)) * sign
        patch = support & (abs(y - lateral) < 0.034) & (z > height - 0.057)
    else:
        if span[1] < 0.13 or span[2] < (0.12 if slope else 0.06) or not 0.196 < high[2] < 0.353:
            return None
        height = float(min(0.274, high[2] - min(0.057, span[2] * 0.48)))
        quantile = 0.38 if height > 0.234 else (0.48 if sign < 0 else 0.65)
        lateral = float(min(np.quantile(y[support] * sign, quantile), 0.24)) * sign
        if sign < 0 and height > 0.20:
            # Leave room for the wrist to pass the right door.
            lateral = -0.18
            height = min(0.271, height)
        patch = support & (abs(y - lateral) < 0.032) & (abs(z - height) < 0.028)
    if patch.sum() < 12:
        return None
    contact_x = float(np.median(u[patch]) - slope * (height - 0.25))
    if not start < contact_x < stop:
        return None
    return count, [contact_x, lateral, height]


def estimate(cloud, *, opening=False):
    """Require a continuous supported patch and agreement across visible sides."""
    for slope in (0.0, 0.28):
        choices = [hit for sign in (1, -1) if (hit := _face(cloud, sign, opening, slope))]
        if not choices:
            continue
        if len(choices) == 2 and abs(choices[0][1][0] - choices[1][1][0]) > 0.014:
            raise ValueError("ambiguous_drawer_front")
        method = "drawer_rim_v1" if opening else "drawer_face_v1"
        return dict(status="success", frame="robot_base", position=max(choices)[1], method=method)
    raise ValueError("drawer_front_not_visible")


def base_actions():
    """Four ticks in reverse and four braking ticks on the PandaOmron chassis."""
    for tick in range(8):
        action = np.zeros(12, dtype=np.float32)
        action[7] = -0.75 if tick < 4 else 0.0
        action[11] = 1.0
        yield action


def retreat(ctx, *, dx, dy, dyaw):
    """This primitive supports just the short, calibrated approach correction."""
    if (dx, dy, dyaw) != (-RETREAT, 0.0, 0.0):
        return dict(status="refused", reason="unsupported_base_delta")
    for action in base_actions():
        ctx.step(action)
    # No world pose or inverse simulation dynamics are available to this
    # policy. A fresh fit below must establish reachability after repositioning.
    return dict(status="success", steps_executed=8)


def open_route(position, *, travel=0.32, pitch=0.0, yaw=math.pi / 2, start=0.0, offset=0.012, below=0.021):
    x, y, z = position
    x += offset
    z -= below
    yield Phase([0.282, 0.52 * y, 0.49], -0.285, 0.0, 54, start, False, "clearance")
    yield Phase([x - 0.056, y, z + 0.125], pitch, yaw, 67, start, False, "clearance")
    yield Phase([x, y, z + 0.066], pitch, yaw, 48, start, False, "approach")
    yield Phase([x, y, z], pitch, yaw, 50, start, False, "align")
    yield Phase([x, y, z], pitch, yaw, 17, start, True, "grasp", True)
    for dist in np.linspace(0.0, travel, OPEN_LENGTH - 4)[1:]:
        yield Phase([x - dist, y, z], pitch, yaw, 15, start + dist, True, "pull")


def pull(ctx, measurement):
    if measurement.get("method") != "drawer_rim_v1" or measurement.get("frame") != "robot_base":
        return "refused"
    position = measurement["position"]
    # On the high face the shelf above the drawer can leave very little
    # clearance behind the lip. Tilt the palm toward the robot.
    narrow = 0.26 < position[2] < 0.30
    route = open_route(position, pitch=-0.32, offset=-0.004, below=0.002) if narrow else open_route(position)
    for phase in route:
        feedback = ctx.call(
            "move_to_pose",
            position=phase.position,
            yaw=phase.yaw,
            pitch=phase.pitch,
            steps=phase.steps,
            closed=phase.closed,
            settle=phase.hold,
            tolerance=0.006,
        )
        if phase.name in ("grasp", "pull") and feedback.get("gripper_width_m", 0.0) < 0.007:
            return "uncertain"
        if feedback["status"] == "success":
            continue
        if (
            feedback.get("reason") != "pose_not_reached"
            or feedback["position_error_m"] > 0.059
            or feedback["rotation_error_rad"] > 0.48
        ):
            return feedback["status"]
    return "uncertain"


def perform(ctx, measurement):
    if measurement.get("method") != "drawer_face_v1" or measurement.get("frame") != "robot_base":
        return "refused"
    contact = measurement["position"]
    narrow = contact[2] > 0.234 or contact[1] < 0
    inset = contact[1] < 0 and contact[2] > 0.20
    for phase in close_route(contact, narrow=narrow, inset=inset, pitch=0.22 if narrow else -0.23):
        feedback = ctx.call(
            "move_to_pose",
            position=phase.position,
            yaw=phase.yaw,
            pitch=phase.pitch,
            steps=phase.steps,
            closed=True,
            tolerance=0.009,
        )
        if feedback["status"] == "success":
            continue
        if (
            feedback.get("reason") != "pose_not_reached"
            or feedback["position_error_m"] > 0.060
            or feedback["rotation_error_rad"] > 0.48
        ):
            return feedback["status"]
    return "uncertain"
