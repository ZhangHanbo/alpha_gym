"""TAMP refinement for the bottom-hinged door of a countertop oven."""

from __future__ import annotations

from itertools import product
from math import pi

import numpy as np

from ..harness.adapters.kitchen_burner import displacements
from ..harness.adapters.kitchen_counter_door import OPEN, PULLS, path, translation
from .kitchen_pull import _rail, solve_fixture
from .kitchen_slide import translate

TASK = (OPEN, "door_joint", "toaster_oven")


def consistent(move):
    target = move.get("object", "")
    if (
        not isinstance(target, str)
        or not target.startswith("toaster_oven_")
        or not target.endswith("_door_joint")
    ):
        return False
    sequence = ["clearance", "approach", "align", "grasp", *(["pull"] * PULLS)]
    if move.get("controls") != [
        dict(name=name, closed=i >= 3, hold=i == 3) for i, name in enumerate(sequence)
    ]:
        return False
    geom = move.get("geometry")
    if not isinstance(geom, dict):
        return False
    angle = geom.get("predicted_angles")
    bar = geom.get("handle")
    if (
        not isinstance(bar, list)
        or len(bar) != 3
        or not all(type(t) in (int, float) and abs(t) < 1 for t in bar)
        or translation(bar) != move.get("base_delta_m")
        or not isinstance(angle, list)
        or len(angle) != len(sequence)
        or not all(type(t) in (int, float) and abs(t) < 1.6 for t in angle)
        or abs(angle[0]) > 0.025
        or not 1.27 < angle[-1] < 1.58
    ):
        return False
    delta = np.diff(angle)
    return bool(np.all(delta[:3] == 0) and np.all((0.0 < delta[3:]) & (delta[3:] <= 0.21)))


def proposals(arm, backend):
    m, d = arm.model, arm.data
    key = backend._native.unwrapped.env.toaster_oven.naming_prefix + TASK[1]
    joint = m.joint(key).id
    base = backend._base_rotation()
    origin = backend._state("base_position")
    axis = base.inv().apply(d.xaxis[joint])
    pivot = base.inv().apply(d.xanchor[joint] - origin)
    start = float(arm.home[m.jnt_qposadr[joint]])
    travel = float(m.jnt_range[joint, 1])
    if (
        m.jnt_type[joint] != arm.mj.mjtJoint.mjJNT_HINGE
        or axis[1] > -0.99
        or abs(start) > 0.025
        or not 1.33 <= travel <= 1.58
    ):
        return []
    fingers = [m.jnt_qposadr[j] for j in range(m.njnt) if m.joint(j).name.startswith("gripper0_")]
    rail = _rail(arm, joint, base, origin, pivot)
    if rail is None or len(fingers) != 2:
        return []
    bar, extent = rail
    delta = translation(bar)
    shift = np.array([*delta, 0.0])
    initial = arm.home.copy()
    solutions = []
    try:
        for dx, dy in displacements(*delta):
            if not translate(arm, base, dx, dy):
                return []
        for yaw, (pitch, tilt), depth in product(
            (-pi / 2, pi / 2),
            ((-1.26, 0.215), (-1.16, 0.22), (-1.30, 0.22), (-1.22, 0.152), (-1.11, 0.07), (-1.35, 0.0)),
            (0.0, 0.002, -0.004),
        ):
            phases = list(
                path(
                    pivot - shift,
                    bar - shift,
                    travel,
                    start=start,
                    pitch=pitch,
                    tilt=tilt,
                    yaw=yaw,
                    depth=depth,
                )
            )
            move = solve_fixture(
                arm,
                joint,
                fingers,
                base,
                origin + base.apply(shift),
                phases,
                extent[2],
                operator="pull_handle",
            )
            if move is None:
                continue
            move.update(
                fixture=TASK[2],
                base_delta_m=delta,
                geometry=dict(
                    axis=axis.tolist(),
                    opening_rad=start,
                    handle=bar.tolist(),
                    predicted_angles=[phase.joint_position for phase in phases],
                ),
            )
            solutions.append(
                dict(
                    moves=[move],
                    frame="world",
                    scope="articulated_pose_ik_and_keyframe_contacts",
                    pending=["continuous_swept_volume", "handle_friction", OPEN],
                )
            )
            if len(solutions) == 3:
                break
    finally:
        arm.home = initial
        d.qpos[:] = initial
        arm.mj.mj_fwdPosition(m, d)
    return solutions
