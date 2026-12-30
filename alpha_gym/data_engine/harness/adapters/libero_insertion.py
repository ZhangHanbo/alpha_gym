"""Open the top drawer when needed, then insert a bowl by the exposed rim.

The single public camera can lose sight of the bowl behind a moving drawer.
Record both before pulling. Require a new observation of the opening and
consume the resulting access measurement only at the matching control tick.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import libero_drawers as drawers
from . import libero_landmarks as landmarks
from .libero_setting import _point


@dataclass(frozen=True)
class Access:
    tick: int
    source: np.ndarray
    handle: np.ndarray
    axis: np.ndarray
    large: bool


def _tray(result, *, closed, previous=None):
    if result.get("status") != "success":
        return None
    point = _point(result)
    axis = drawers._direction(result)
    x, y, z = point
    error = result.get("descriptor_distance")
    # A partially extended drawer exposes less of the floor than the
    # initial open examples. Constrain its fit along the known slide line.
    limit = 20 if closed else 29
    if previous is not None:
        delta = point - previous
        if not 0.095 < -np.dot(axis, delta) < 0.172 or np.linalg.norm(delta[[0, 2]]) > 0.012:
            return None
        limit = 34
    if type(error) not in (float, int) or not 0 <= error < limit:
        return None
    if abs(x) > 0.12 or abs(z - 1.089) > 0.018:
        return None
    if closed:
        if axis[1] > 0 or not -0.23 < y < -0.105:
            return None
    elif not -0.092 < -axis[1] * y < 0.082:
        # Open drawers face either end of the table.
        return None
    return point, axis


def _yellow_lip(rgb, fixed):
    """Measure the continuous yellow floor up to the dark front seam.

    A flush door template gives the row of the rail before motion. The
    current columns of the floor, not the commanded travel, give the depth.
    """
    if rgb.dtype != np.uint8 or rgb.shape != (128, 128, 3):
        raise ValueError("requires_128px_rgb")
    model = landmarks._filters("flush top drawer")[0][0]
    plane = np.asarray(model["plane"])
    pixel = np.linalg.solve(plane, [*fixed[:2], 1.0])
    x, y = np.rint(pixel[:2] / pixel[2]).astype(int)
    if not (14 < x < 51 and 40 < y < 90):
        raise ValueError("rail_out_of_view")
    r, g, b = rgb[y - 8 : y + 9].astype(int).transpose(2, 0, 1)
    yellow = (r - b > 40) & (g - b > 18) & (r > 100)
    # Require contiguous shelf support and a visible boundary. No extrapolation
    # from handle displacement if the hand or bowl blocks this observation.
    support = yellow[:, x:].sum(0)
    end = np.flatnonzero(support <= 9)
    if not len(end) or not 13 <= end[0] <= 29 or np.any(support[: end[0] - 1] < 14):
        raise ValueError("drawer_floor_unobserved")
    edge = x + int(end[0])
    if np.any(yellow[:, edge : edge + 3].sum(0) > 9) or np.max(yellow[:, edge + 3 : edge + 7].sum(0)) < 10:
        raise ValueError("drawer_lip_uncertain")
    return landmarks._point((edge + 4.5, y), model["height"], plane)


def _measure(adapter):
    ctx = adapter.ctx
    extended = ctx.call("locate", query="extended top drawer")
    flush = ctx.call("locate", query="flush top drawer")
    opened = _tray(extended, closed=False)
    closed = _tray(flush, closed=True)
    if (opened is None) == (closed is None):
        raise ValueError("ambiguous_drawer_state")
    bowl = ctx.call("locate", query="counter bowl")
    if bowl["status"] != "success":
        return bowl
    source = _point(bowl)
    radius = bowl.get("radius_m")
    if type(radius) not in (float, int) or not (0.042 < radius < 0.054 or 0.064 < radius < 0.076):
        raise ValueError("unknown_bowl_radius")
    if not (-0.23 < source[0] < 0.15 and abs(source[1]) < 0.25 and abs(source[2] - 0.898) < 0.015):
        raise ValueError("bowl_out_of_view")
    large = radius > 0.06
    if closed is not None:
        fixed, axis = closed
        result = drawers._open(adapter, fixed, axis, travel=0.122 if large else 0.114)
        if result != "success":
            return dict(status=result, reason="drawer_motion_failed")
        observed = ctx.call("locate", query="extended top drawer")
        moved = _tray(observed, closed=False, previous=fixed)
        if large and moved is None:
            handle = _yellow_lip(ctx.obs["cameras"]["agentview"]["rgb"], fixed)
        elif moved is not None and np.dot(axis, moved[1]) > 0.98:
            handle = moved[0]
        else:
            raise ValueError("drawer_opening_unobserved")
        delta = handle - fixed
        if not 0.095 < -np.dot(axis, delta) < 0.172 or np.linalg.norm(delta[[0, 2]]) > 0.019:
            raise ValueError("opening_unverified")
        receipt = dict(status="success", displacement_m=delta.tolist())
    else:
        handle, axis = opened
        receipt = dict(status="success", opening="already_open")
    adapter.access = Access(ctx.tick, source, handle, axis, large)
    return receipt


def prepare(adapter):
    adapter.access = None
    try:
        return _measure(adapter)
    except (KeyError, ValueError, np.linalg.LinAlgError) as error:
        return dict(status="uncertain", reason=str(error))


def insert(adapter):
    access, adapter.access = adapter.access, None
    if access is None or access.tick != adapter.ctx.tick:
        return dict(status="uncertain", reason="drawer_measurement_required")
    if not access.large and access.axis[1] < 0:
        intent = drawers.Intent("drawer_open_store", "top", "drawer bowl")
        result = drawers._insert(adapter, intent, access.source, access.handle, access.axis)
        if result != "success":
            return dict(status=result, reason="bowl_transfer_failed")
        return dict(status="uncertain", reason="effect_not_confirmed")
    return _outside(adapter, access)


def _outside(adapter, access):
    """Clear a mirrored rail from the near edge, or move a wide bowl around the front."""
    axis = access.axis
    if access.large:
        offset = np.array([-0.065, 0.0, 0.047])
        hand = drawers._hand(0.43 * axis[1], np.pi / 2)
    else:
        offset = np.array([0.0, -0.046, 0.029])
        hand = drawers._hand(0.19, 0.0)
    grip = access.source + offset
    landing = access.handle + axis * 0.086 + offset
    landing[2] = access.handle[2] + (0.087 if access.large else 0.062)
    if access.large:
        clear = grip - axis * 0.086 + [-0.008, 0.0, 0.107]
    else:
        clear = grip - axis * 0.040 + [0.0, 0.0, 0.115]
    high = clear + [0.0, 0.0, 0.153]
    over = landing + [0.0, 0.0, 0.061 if access.large else 0.078]
    stages = [
        ("approach", high, "open", 54, 0.05),
        ("align", clear, "open", 32, 0.05),
        ("lower", grip, "open", 39, 0.025),
        ("grasp", None, "closed", 12, 0.0),
        ("lift", clear, "closed", 38, 0.025),
        ("lift", high, "closed", 38, 0.04),
        ("transport", over, "closed", 55, 0.04),
        ("descend", landing, "closed", 38, 0.021),
        ("release", None, "open", 12, 0.0),
        ("retreat", over, "open", 52, 0.04),
    ]
    return adapter._run(hand, stages)
