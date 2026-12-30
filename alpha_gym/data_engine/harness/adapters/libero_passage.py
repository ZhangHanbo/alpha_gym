"""Visual drawer access for a table-height rail with dishes in its path."""

from __future__ import annotations

import numpy as np


def front(ctx, level):
    """Register the upright drawer stack to the visible upper rail."""
    handle = ctx.call("locate", query="flush top drawer")
    if handle["status"] != "success":
        return handle
    if not np.allclose(handle.get("direction", [0.0, 0.0, 0.0]), [0.0, -1.0, 0.0], atol=0.03):
        return dict(status="uncertain", reason="cabinet_facing_unresolved")
    point = np.array(handle["position"], dtype=float)
    if abs(point[0]) > 0.16 or not -0.28 < point[1] < -0.09 or abs(point[2] - 1.089) > 0.025:
        return dict(status="uncertain", reason="cabinet_outside_work_area")
    point[2] -= {"top drawer": 0.0, "middle drawer": 0.074, "bottom drawer": 0.143}[level]
    return dict(status="success", position=point.tolist())


def _blocks(rail, point, radius):
    """Overlap of a dish footprint and the swept front of the drawer."""
    dx, dy = (point - rail)[:2]
    return abs(dx) < 0.111 + radius and -radius < dy < 0.16 + radius


def _shift(adapter, center, offset, bay, height):
    grip = center + offset
    target = np.array(bay) + offset
    down = [0.0, 1.0, 0.0, 0.0]
    for name, point, state, steps, speed in (
        ("approach", grip + [0.0, 0.0, 0.116], "open", 60, 0.05),
        ("descend", grip, "open", 25, 0.043),
        ("grasp", None, "closed", 9, 0.0),
        ("lift", np.r_[grip[:2], height], "closed", 52, 0.042),
        ("carry", np.r_[target[:2], height], "closed", 55, 0.045),
        ("lower", target, "closed", 32, 0.047),
        ("release", None, "open", 12, 0.0),
        ("retreat", np.r_[target[:2], height], "open", 47, 0.045),
    ):
        result = adapter.stage(name, point, down, state, steps, speed)
        if result["status"] != "success":
            return dict(result, stage=name)
    return None


def bottom(adapter):
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    ctx = adapter.ctx
    found = front(ctx, "bottom drawer")
    if found["status"] != "success":
        return found
    rail = np.asarray(found["position"])
    bowl = ctx.call("locate", query="drawer bowl")
    plate = ctx.call("locate", query="counter plate")
    for dish in (bowl, plate):
        if dish["status"] != "success":
            return dish
    plate_at, bowl_at = np.asarray(plate["position"]), np.asarray(bowl["position"])
    if np.linalg.norm(plate_at[:2] - bowl_at[:2]) < 0.105:
        return dict(status="uncertain", reason="dish_locations_overlap")
    clear_plate = _blocks(rail, plate_at, 0.07)
    if clear_plate:
        # Avoid forcing a tilted plate down against the counter. The
        # opposite-side bowl bay leaves space for the plate to settle.
        failure = _shift(adapter, plate_at, [0.0, 0.058, 0.010], [0.066, 0.088, 0.976], 1.048)
        if failure:
            return failure
    if _blocks(rail, bowl_at, 0.052):
        bay = [-0.057, 0.246, 0.924] if clear_plate else [0.084, 0.096, 0.924]
        failure = _shift(adapter, bowl_at, [0.0, 0.047, 0.030], bay, 1.09 if clear_plate else 1.048)
        if failure:
            return failure
    # An oblique grip clears both the worktop and the middle drawer.
    pitch, yaw, roll = 0.44, -0.39, 1.02
    grip = rail + [-0.013, 0.008, 0.001]
    backward = np.array([np.sin(yaw), np.cos(yaw), 0.0])
    approach = np.cos(pitch) * backward + [0, 0, np.sin(pitch)]
    side = np.cross(backward, [0.0, 0.0, 1.0])
    basis = np.column_stack((np.cross(approach, side), side, -approach))
    wrist = Rotation.from_matrix(basis) * Rotation.from_euler("z", roll + np.pi / 2)
    return adapter._run(
        np.roll(wrist.as_quat(), 1).tolist(),
        (
            ("orient", grip + approach * 0.13 + [0, 0, 0.06], "open", 52, 0.05),
            ("align", grip + approach * 0.06, "open", 46, 0.05),
            ("approach", grip, "open", 22, 0.044),
            ("grasp", None, "closed", 10, 0.0),
            ("pull", grip + [0, 0.16, 0], "closed", 36, 0.043),
        ),
    )
