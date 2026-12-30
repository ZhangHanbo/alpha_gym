"""Bind the requested stove joint and check mobile approach, grasp and wrist rotation."""

from __future__ import annotations

from itertools import product

import numpy as np

from ..harness.adapters.kitchen_burner import ON, TURN, burner, displacements, route, translation
from .kitchen_pull import solve_fixture
from .kitchen_slide import translate


def _fin(arm, joint, base, origin, *, overhead):
    m, data = arm.model, arm.data
    body = m.jnt_bodyid[joint]
    enabled = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    indices = np.flatnonzero((m.geom_bodyid == body) & enabled & (m.geom_type == arm.mj.mjtGeom.mjGEOM_BOX))
    if len(indices) != 1:
        return None
    index = indices[0]
    orientation = base.inv().as_matrix() @ data.geom_xmat[index].reshape(3, 3)
    extent = np.abs(orientation) @ m.geom_aabb[index, 3:]
    if not (
        0.003 < extent[1] < (0.014 if overhead else 0.011) and 0.012 < extent[0 if overhead else 2] < 0.030
    ):
        return None
    return base.inv().apply(data.geom_xpos[index] - origin), float(extent[1])


def proposals(arm, backend, instruction):
    """The language and native task must identify the same burner."""
    name = burner(instruction)
    env = backend._native.unwrapped.env
    if not name or name.replace(" ", "_") != env.knob:
        return []
    m, d = arm.model, arm.data
    key = env.stove.naming_prefix + "knob_" + env.knob + "_joint"
    ids = [i for i in range(m.njnt) if m.joint(i).name == key]
    if len(ids) != 1:
        return []
    joint = ids[0]
    base = backend._base_rotation()
    origin = backend._state("base_position")
    pivot = base.inv().apply(d.xanchor[joint] - origin)
    angle = float(arm.home[m.jnt_qposadr[joint]])
    axis = base.inv().apply(d.xaxis[joint])
    overhead = np.allclose(axis, [0, 0, 1], atol=0.01)
    fingers = [m.jnt_qposadr[i] for i in range(m.njnt) if m.joint(i).name.startswith("gripper0_")]
    if (
        m.jnt_type[joint] != arm.mj.mjtJoint.mjJNT_HINGE
        or not (overhead or np.allclose(axis, [-1, 0, 0], atol=0.01))
        or abs(angle) > 0.025
        or angle + TURN[-1] > m.jnt_range[joint, 1]
        or len(fingers) != 2
    ):
        return []
    fin = _fin(arm, joint, base, origin, overhead=overhead)
    if fin is None:
        return []
    handle, radius = fin
    protrusion = float((handle - pivot) @ axis)
    if (
        not (-0.005 if overhead else 0.001) < protrusion < 0.032
        or np.linalg.norm(handle - pivot - protrusion * axis) > 0.006
    ):
        return []
    # Aim just outside the end cap. A deeper fin needs more insertion clearance.
    rear = pivot[2] > 0.3
    depth = 0.016 if rear else (0.011 if overhead else float(np.clip(protrusion, 0.009, 0.014)))
    try:
        delta = translation(pivot + axis * depth)
    except ValueError:
        return []
    home = arm.home.copy()
    candidates = []
    try:
        for dx, dy in displacements(*delta) if any(delta) else ():
            if not translate(arm, base, dx, dy):
                return []
        shifted = [*delta, 0.0]
        pitches = (
            (0.0, -0.18, -0.35, -0.49)
            if overhead
            else ((-1.61, -1.79, -1.31) if rear else (-1.35, -1.49, -1.23))
        )
        for pitch, offset in product(pitches, (0.0, -0.004, 0.003)):
            position = pivot - shifted + axis * (depth + offset)
            steps = list(route(position.tolist(), pitch=pitch, start=angle))
            move = solve_fixture(
                arm, joint, fingers, base, origin + base.apply(shifted), steps, radius, operator="turn_knob"
            )
            if move is None:
                continue
            move.update(
                fixture="burner",
                base_delta_m=delta,
                geometry=dict(
                    pivot=pivot.tolist(),
                    fin=handle.tolist(),
                    pitch=pitch,
                    predicted_angles=[step.joint_position for step in steps],
                ),
            )
            candidates.append(
                dict(
                    moves=[move],
                    frame="world",
                    scope="mobile_knob_ik_and_keyframe_contacts",
                    pending=["continuous_swept_volume", "finger_friction", ON],
                )
            )
            if len(candidates) == 3:
                break
    finally:
        arm.home = home
        arm.data.qpos[:] = home
        arm.mj.mj_fwdPosition(m, arm.data)
    return candidates
