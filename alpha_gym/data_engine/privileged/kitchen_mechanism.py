"""Ground overhead pushes on a detached, fresh teacher snapshot."""

from __future__ import annotations

from itertools import product
from math import pi

import numpy as np

from ..harness.adapters.kitchen_mechanism import FIXTURES, KETTLE, MIXER, TOASTER, cover, lever
from ..harness.adapters.kitchen_pull import Phase
from .kitchen_pull import solve_fixture

JOINTS = {KETTLE: "lid_joint", MIXER: "head_joint", TOASTER: "lever_joint"}
TASKS = {
    name: (goal, JOINTS[goal], FIXTURES[goal])
    for name, goal in [
        ("CloseElectricKettleLid", KETTLE),
        ("CloseStandMixerHead", MIXER),
        ("TurnOnToaster", TOASTER),
    ]
}


def operator(goal):
    return "push_lever" if goal == TOASTER else "close_cover"


def consistent(move, goal):
    target = move.get("object")
    pushes = 3 if goal == TOASTER else 9
    names = ["clearance", "approach", "align", *(["push"] * pushes), "retreat"]
    controls = [
        dict(name=name, closed=True, hold=index == len(names) - 2) for index, name in enumerate(names)
    ]
    return (
        isinstance(target, str)
        and target.startswith(FIXTURES[goal] + "_")
        and target.endswith("_" + JOINTS[goal])
        and move.get("fixture") == FIXTURES[goal]
        and move.get("operator") == operator(goal)
        and move.get("controls") == controls
        and "base_retreat_m" not in move
        and "base_delta_m" not in move
    )


def _joint(native, model, goal):
    fixture = getattr(native, FIXTURES[goal])
    if goal == TOASTER:
        # Follow the upstream slot-to-lever mapping, independent of MJCF order.
        slots = range(len(fixture.get_state(native)))
        loaded = next((i for i in slots if fixture.check_slot_contact(native, "obj", i)), 0)
        name = fixture._joint_names.get(f"lever_{loaded}")
    else:
        name = fixture.naming_prefix + JOINTS[goal]
    return next((j for j in range(model.njnt) if model.joint(j).name == name), None)


def _routes(arm, joint, base, origin, goal):
    model, data = arm.model, arm.data
    frame = base.inv()
    pivot = frame.apply(data.xanchor[joint] - origin)
    axis = frame.apply(data.xaxis[joint])
    q = float(data.qpos[model.jnt_qposadr[joint]])
    body = model.jnt_bodyid[joint]
    span = 0.0
    yaws = (0.0, pi / 2, -pi / 2)
    for k in np.flatnonzero((model.geom_bodyid == body) & (model.geom_contype != 0)):
        mat = data.geom_xmat[k].reshape(3, 3)
        pos = frame.apply(data.geom_xpos[k] + mat @ model.geom_aabb[k, :3] - origin)
        half = abs(frame.as_matrix() @ mat) @ model.geom_aabb[k, 3:]
        if goal == TOASTER and model.geom(k).name.endswith("lever_handle"):
            if axis[2] > -0.99:
                return
            travel = float(model.jnt_range[joint, 1])
            for gap, pitch, yaw, side in product(
                (0.006, 0.009, 0.002), (-0.32, -0.48, -0.17, 0.0, -0.6), yaws, (-0.6, -1.0, 0.0)
            ):
                start = pos + [side * half[0], 0.0, half[2] + gap]
                yield list(lever(start, travel, pitch, yaw))
            return
        span = max(span, float(pos[2] + half[2] - pivot[2]))
    if goal == TOASTER or q <= 0.1 or span <= 0.0 or abs(axis[2]) > 0.02:
        return
    if goal == MIXER:
        if pivot[1] < -0.23 and q > 1.3:
            approach = Phase([0.269, -0.22, 0.65], -0.36, 0.0, 54, q, True, "clearance")
            yield list(cover(pivot, axis, q, span * 0.89, 0.124, -0.36, 0.0, -0.019, clearance=approach))
        r, h = (0.225, 0.124) if q > 1.3 else (0.165, 0.105)
        options = product(
            (r, r - 0.025, r + 0.016),
            (h, h + 0.018, h - 0.018),
            (-0.36, 0.0, -0.55),
            yaws,
            (-0.019, 0.0, 0.023),
        )
    else:
        options = product(
            (span * 0.7, span * 0.55, span * 0.8),
            (0.016, 0.022, 0.011, 0.006),
            (0.0, -0.2, 0.2),
            yaws,
            (0.0, 0.01, -0.01),
        )
    for variant in options:
        yield list(cover(pivot, axis, q, *variant))


def proposals(arm, backend, goal):
    model = arm.model
    joint = _joint(backend._native.unwrapped.env, model, goal)
    kind = arm.mj.mjtJoint.mjJNT_SLIDE if goal == TOASTER else arm.mj.mjtJoint.mjJNT_HINGE
    if joint is None or model.jnt_type[joint] != kind:
        return []
    fingers = [model.jnt_qposadr[i] for i in range(model.njnt) if model.joint(i).name.startswith("gripper0_")]
    base = backend._base_rotation()
    origin = backend._state("base_position")
    solutions = []
    for phases in _routes(arm, joint, base, origin, goal):
        move = solve_fixture(arm, joint, fingers, base, origin, phases, 0.001, operator=operator(goal))
        if move is None:
            continue
        move["fixture"] = FIXTURES[goal]
        solutions.append(
            dict(
                moves=[move],
                frame="world",
                scope="push_ik_and_keyframe_contacts",
                pending=["continuous_swept_volume", "fixture_contact", goal],
            )
        )
        if len(solutions) == 3:
            break
    return solutions
