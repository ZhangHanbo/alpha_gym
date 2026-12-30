"""Search finite, signed dial turns on a detached PandaOmron and appliance."""

from __future__ import annotations

from itertools import product
from math import pi

import numpy as np

from ..harness.adapters.kitchen_burner import displacements
from ..harness.adapters.kitchen_oven_dial import HEAT, TIMER, direction, route, translation
from .kitchen_pull import solve_fixture
from .kitchen_slide import translate

TASKS = {
    "TurnOnToasterOven": (TIMER, "knob_time_joint", "timer"),
    "AdjustToasterOvenTemperature": (HEAT, "knob_temp_joint", "thermostat"),
}
JOINTS = {goal: suffix for goal, suffix, _ in TASKS.values()}


def consistent(move, goal, instruction):
    target = move.get("object", "")
    if not (
        isinstance(target, str) and target.startswith("toaster_oven_") and target.endswith("_" + JOINTS[goal])
    ):
        return False
    controls = move.get("controls", [])
    names = ["clearance", "clearance", "approach", "align", "grasp", *(["turn"] * 6)]
    if controls != [dict(name=name, closed=i >= 4, hold=i == 4) for i, name in enumerate(names)]:
        return False
    changes = move.get("geometry", {}).get("predicted_angles", [])
    if (
        not isinstance(changes, list)
        or len(changes) != len(names)
        or not all(type(x) in (int, float) and np.isfinite(x) for x in changes)
    ):
        return False
    signed = np.diff(changes) * direction(instruction)
    return bool(np.all(signed[:4] == 0) and np.all((0.0 < signed[4:]) & (signed[4:] <= 0.25)))


def proposals(arm, backend, goal, instruction):
    model, data = arm.model, arm.data
    prefix = backend._native.unwrapped.env.toaster_oven.naming_prefix
    joint = model.joint(prefix + JOINTS[goal]).id
    geom = model.geom(prefix + JOINTS[goal].removesuffix("_joint") + "_main").id
    if (
        model.geom_bodyid[geom] != model.jnt_bodyid[joint]
        or model.jnt_type[joint] != arm.mj.mjtJoint.mjJNT_HINGE
    ):
        return []
    base = backend._base_rotation()
    frame = base.inv()
    origin = backend._state("base_position")
    pivot = frame.apply(data.xanchor[joint] - origin)
    axis = frame.apply(data.xaxis[joint])
    start = float(arm.home[model.jnt_qposadr[joint]])
    sign = direction(instruction)
    amount = sign * (0.85 if goal == TIMER else 1.24)
    low, high = model.jnt_range[joint]
    if axis[0] < 0.94 or abs(axis[1]) > 0.03 or not low <= start + amount <= high:
        return []
    if goal == TIMER and (abs(start) > 0.025 or sign < 0):
        return []
    if goal == HEAT and (start < (low + high) / 2) != (sign > 0):
        return []
    fingers = [model.jnt_qposadr[j] for j in range(model.njnt) if model.joint(j).name.startswith("gripper0_")]
    if len(fingers) != 2:
        return []
    matrix = data.geom_xmat[geom].reshape(3, 3)
    bounds = model.geom_aabb[geom]
    center = frame.apply(data.geom_xpos[geom] + matrix @ bounds[:3] - origin)
    fin = frame.apply(matrix[:, int(np.argmax(bounds[3:]))])
    if np.linalg.norm(center - pivot) > 0.032 or abs(fin @ axis) > 0.25:
        return []
    yaw = float(np.arctan2(fin[1], fin[2]) % pi)
    if yaw > 2.07:
        yaw -= pi
    pitch = -1.16 if pivot[2] < 0.375 else float(-pi / 2 - np.arctan2(axis[2], axis[0]))
    half = float(min(bounds[3], bounds[5]))
    delta = translation(center)
    home = arm.home.copy()
    solutions = []
    try:
        for dx, dy in displacements(*delta) if any(delta) else ():
            if not translate(arm, base, dx, dy):
                return []
        xyz = [*delta, 0.0]
        for depth, tilt, roll in product(
            (0.003, 0.008, -0.002, 0.013),
            (0.0, 0.15, -0.10, 0.29, 0.42),
            (yaw, yaw + (pi if yaw <= 0 else -pi)),
        ):
            contact = center - axis * depth - xyz
            phases = list(route(contact.tolist(), roll, pitch + tilt, amount, start=start))
            move = solve_fixture(
                arm, joint, fingers, base, origin + base.apply(xyz), phases, half, operator="turn_knob"
            )
            if move is None:
                continue
            move.update(
                fixture="timer" if goal == TIMER else "thermostat",
                base_delta_m=delta,
                geometry=dict(
                    pivot=pivot.tolist(),
                    fin=center.tolist(),
                    predicted_angles=[p.joint_position for p in phases],
                ),
            )
            solutions.append(
                dict(
                    moves=[move],
                    frame="world",
                    scope="mobile_knob_ik_and_keyframe_contacts",
                    pending=["continuous_swept_volume", "finger_friction", goal],
                )
            )
            if len(solutions) == 3:
                break
    finally:
        arm.home = home
        data.qpos[:] = home
        arm.mj.mj_fwdPosition(model, data)
    return solutions
