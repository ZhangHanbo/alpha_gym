"""Detached slide refinement for a refrigerator drawer."""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import chain, product

import numpy as np

from ..harness.adapters.kitchen_slide import OPEN, RETREAT, close_route, open_route
from .kitchen_pull import solve_fixture


def _front(arm, base, origin, joint):
    """Return the left and right limits of the top of the collidable front."""
    m, data = arm.model, arm.data
    enabled = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    front = []
    for k in np.flatnonzero((m.geom_bodyid == m.jnt_bodyid[joint]) & enabled):
        rot = data.geom_xmat[k].reshape(3, 3)
        center = base.inv().apply(data.geom_xpos[k] + rot @ m.geom_aabb[k, :3] - origin)
        ext = abs(base.inv().as_matrix() @ rot) @ m.geom_aabb[k, 3:]
        # French-door models split a thin face into two posts, a lower
        # panel and a top rail. Their common leading plane defines one rim.
        if 0.003 < ext[0] < 0.045 and (
            (ext[1] > 0.025 and ext[2] > 0.03) or (ext[1] > 0.15 and ext[2] > 0.006)
        ):
            front.append((center - ext, center + ext))
    if not front:
        return None
    edge = min(low[0] for low, _ in front)
    parts = [(low, high) for low, high in front if low[0] < edge + 0.015]
    lo = np.min([low for low, _ in parts], axis=0)
    hi = np.max([high for _, high in parts], axis=0)
    if hi[1] - lo[1] < 0.32 or hi[2] - lo[2] < 0.14:
        return None
    return lo, hi


def _contacts(height):
    # Near the pedestal the same palm orientation can either hit an open
    # door or run out of reach at the rim. Vary entry, face depth and wrist
    # angle together. Narrow drawers permit a contact nearer the top.
    if height < 0.26:
        yield 0.43, -0.38, 1.05, 0.030, True
        for fraction in (0.29, 0.35, 0.40):
            yield fraction, -0.38, -1.75, 0.061, False
    yield 0.23, -0.23, 0.0, 0.061, False
    yield 0.175, 0.22, 0.0, 0.061, True
    yield from product(
        (0.33, 0.23, -0.33, 0.41, -0.23),
        (0.0, -0.23, 0.32, -0.62),
        (0.0, math.pi / 2, -math.pi / 2),
        (0.061,),
        (False, True),
    )


def translate(arm, base, dx, dy):
    """Sweep a short chassis translation on the detached model before solving the wrist path."""
    m, d = arm.model, arm.data
    ids = [
        k for k in range(m.njnt) if m.joint(k).name.endswith(("_joint_mobile_forward", "_joint_mobile_side"))
    ]
    if len(ids) != 2 or not np.all(m.jnt_type[ids] == arm.mj.mjtJoint.mjJNT_SLIDE):
        return False
    axes = base.inv().apply(d.xaxis[ids])
    offset = axes @ [dx, dy, 0.0]
    if not np.allclose(offset @ axes, [dx, dy, 0], atol=1e-5):
        return False
    indices = m.jnt_qposadr[ids]
    for t in np.linspace(0.0, 1.0, 9):
        d.qpos[indices] = arm.home[indices] + offset * t
        arm.mj.mj_fwdPosition(m, d)
        if arm.collision("no_allowed_contact"):
            return False
    arm.home = d.qpos.copy()
    return True


def _back_up(arm, base):
    return translate(arm, base, -RETREAT, 0.0)


def _open(arm, joint, base, origin, fixture, front, distance, upper, fingers):
    lo, hi = front
    travel = upper * 0.75 - distance
    if not 0.13 < travel < 0.42 or not _back_up(arm, base):
        return []
    # Face geometry is fixed in the scene. The new IK origin follows the
    # translated base. Stored waypoints are absolute world-frame targets.
    origin = origin + base.apply([-RETREAT, 0, 0])
    mid = (hi[1] + lo[1]) * 0.5
    width = float(hi[0] - lo[0])
    if not 0.007 < width < 0.070:
        return []
    side = 1 if mid >= 0 else -1
    candidates = []
    # Near the base, tilt the hand forward so the elbow clears the open
    # door and the wrist stays in range throughout the final pull.
    short = [(0.22, 0.34, -math.pi / 2, 0.022, 0.013)] if lo[0] < 0.32 else []
    general = product(
        (0.21, 0.26, 0.17, -0.16),
        (0.0, -0.32, -0.57, 0.18),
        (np.pi / 2, -np.pi / 2),
        (0.022, 0.012, 0.030),
        (width * 0.5, 0.003, -0.003),
    )
    for lateral, pitch, yaw, below, offset in chain(short, general):
        y = side * lateral
        if not lo[1] + 0.036 < y < hi[1] - 0.036:
            continue
        point = [float(lo[0] + RETREAT), y, float(hi[2])]
        phases = list(
            open_route(point, travel=travel, pitch=pitch, yaw=yaw, start=distance, offset=offset, below=below)
        )
        move = solve_fixture(
            arm, joint, fingers, base, origin, phases, (width - 0.002) / 2, operator="slide_drawer"
        )
        if move is None:
            continue
        move.update(
            fixture=fixture,
            base_retreat_m=RETREAT,
            geometry=dict(opening_m=distance, face=point, pitch=pitch, yaw=yaw, thickness_m=width),
        )
        candidates.append(
            dict(
                moves=[move],
                frame="world",
                scope="base_shift_slide_ik_and_keyframe_contacts",
                pending=["continuous_swept_volume", "grasp_retention", OPEN],
            )
        )
        if len(candidates) == 3:
            break
    return candidates


def _clearance(phases, approach):
    """Move above a tall lip or pass close to the midline between the doors."""
    first, second = phases[:2]
    if approach == "high":
        x, y, z = first.position
        phases[0] = replace(first, position=[0.105, y, z + 0.070])
        x, y, z = second.position
        phases[1] = replace(second, position=[max(0.035, phases[3].position[0] - 0.050), y, z + 0.070])
    elif approach == "central":
        x, y, z = first.position
        phases[0] = replace(first, position=[0.105, 0.42 * y, z])
        x, y, z = second.position
        phases[1] = replace(second, position=[max(0.035, phases[3].position[0] - 0.050), 0.68 * y, z])


def _shifted_close(arm, joint, base, origin, fixture, front, distance, fingers):
    """Back away from a projecting front before solving an independent push."""
    lo, hi = front
    side = 1 if hi[1] + lo[1] >= 0 else -1
    if lo[0] > 0.14 or hi[2] < 0.14 or not _back_up(arm, base):
        return []
    origin = origin + base.apply([-RETREAT, 0, 0])
    height = min(0.274, float(hi[2]) - 0.056)
    elevated = "high" if side < 0 else "straight"
    choices = [
        (0.195, -0.28, 0.0, elevated),
        (0.195, 0.44, 0.0, "central"),
        (0.275, -0.57, 2.65, "straight"),
    ]
    extra = product((0.195, 0.155, 0.225, -0.18), (0.22, -0.28, 0.44), (0.0,), ("high", "central"))
    output = []
    for lateral, pitch, yaw, approach in chain(choices, (p for p in extra if p not in choices)):
        y = side * lateral
        if not lo[1] + 0.021 < y < hi[1] - 0.021:
            continue
        point = [float(lo[0] + RETREAT), y, height]
        phases = list(
            close_route(
                point, travel=distance - 0.004, start=distance, pitch=pitch, yaw=yaw, narrow=True, inset=y < 0
            )
        )
        _clearance(phases, approach)
        move = solve_fixture(arm, joint, fingers, base, origin, phases, 0.0, operator="slide_drawer")
        if move is None:
            continue
        move.update(
            fixture=fixture,
            base_retreat_m=RETREAT,
            geometry=dict(opening_m=distance, face=point, pitch=pitch, yaw=yaw, clearance=approach),
        )
        output.append(
            dict(
                moves=[move],
                frame="world",
                scope="base_shift_slide_ik_and_keyframe_contacts",
                pending=["continuous_swept_volume", "sliding_friction", "fridge_drawer_closed"],
            )
        )
        if len(output) == 3:
            break
    return output


def proposals(arm, joint, base, origin, axis, fixture, *, opening=False):
    m = arm.model
    lower, upper = m.jnt_range[joint]
    distance = float(arm.home[m.jnt_qposadr[joint]])
    front = _front(arm, base, origin, joint)
    if (
        not np.allclose(axis, [-1, 0, 0], atol=0.01)
        or not -0.002 <= distance <= upper + 0.002
        or (not opening and distance <= 0.23)
        or abs(lower) > 0.001
        or front is None
    ):
        return []
    lo, hi = front
    center = (lo[1] + hi[1]) / 2
    side = 1 if center >= 0 else -1
    fingers = [m.jnt_qposadr[j] for j in range(m.njnt) if m.joint(j).name.startswith("gripper0_")]
    if len(fingers) != 2:
        return []
    if opening:
        return _open(arm, joint, base, origin, fixture, front, distance, upper, fingers)
    home = arm.home.copy()
    try:
        shifted = _shifted_close(arm, joint, base, origin, fixture, front, distance, fingers)
    finally:
        arm.home = home
        arm.data.qpos[:] = home
        arm.mj.mj_fwdPosition(arm.model, arm.data)
    if shifted:
        return shifted
    result = []
    for frac, pitch, yaw, below_rim, narrow in _contacts(hi[2]):
        y = center + side * (hi[1] - lo[1]) * frac
        point = [float(lo[0]), float(y), float(hi[2] - below_rim)]
        phases = list(
            close_route(point, travel=distance - 0.005, pitch=pitch, yaw=yaw, start=distance, narrow=narrow)
        )
        move = solve_fixture(arm, joint, fingers, base, origin, phases, 0.0, operator="slide_drawer")
        if move is None:
            continue
        move.update(
            fixture=fixture,
            geometry=dict(axis=axis.tolist(), opening_m=distance, face=point, pitch=pitch, yaw=yaw),
        )
        result.append(
            dict(
                moves=[move],
                frame="world",
                scope="slide_ik_and_keyframe_contacts",
                pending=["continuous_swept_volume", "sliding_friction", "fridge_drawer_closed"],
            )
        )
        if len(result) == 3:
            break
    return result
