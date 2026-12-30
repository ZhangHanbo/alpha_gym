"""Search press and release witnesses using only the teacher's detached geometry."""

from __future__ import annotations

import math
from itertools import product

import numpy as np

from ..harness.adapters.kitchen_appliance import BLENDER, COFFEE, FIXTURES, KETTLE, RETREATS, route
from ..harness.adapters.kitchen_slide import RETREAT
from .kitchen_pull import solve_fixture
from .kitchen_slide import translate

CONTROLS = {
    COFFEE: ("start_button", *(f"start_button_{k}" for k in range(1, 5))),
    KETTLE: ("button_lid_main",),
    BLENDER: ("power_button_main",),
}
TASKS = {
    "StartCoffeeMachine": (COFFEE, "start_button", FIXTURES[COFFEE]),
    "OpenElectricKettleLid": (KETTLE, "button_lid_main", FIXTURES[KETTLE]),
    "TurnOnBlender": (BLENDER, "power_button_main", FIXTURES[BLENDER]),
}


def consistent(move, goal):
    fixture = FIXTURES[goal]
    target = move.get("object", "")
    if (
        not isinstance(target, str)
        or not target.startswith(fixture + "_")
        or not target.endswith(tuple("_" + k for k in CONTROLS[goal]))
    ):
        return False
    phases = ["clearance", "clearance", "approach", "press", "retreat"]
    if goal != KETTLE:
        phases.append("clearance")
    return (
        move.get("fixture") == fixture
        and move.get("operator") == "press_control"
        and move.get("controls") == [dict(name=p, closed=True, hold=p == "press") for p in phases]
        and (
            move.get("base_retreat_m") == RETREATS * RETREAT
            if goal == BLENDER
            else "base_retreat_m" not in move
        )
    )


def _targets(arm, backend, goal, base, origin):
    m, d = arm.model, arm.data
    fixture = getattr(backend._native.unwrapped.env, FIXTURES[goal])
    names = {fixture.naming_prefix + key for key in CONTROLS[goal]}
    pitch = 0.0 if goal == KETTLE else -math.pi / 2
    if goal == BLENDER:
        joint = m.joint(fixture.naming_prefix + "power_button_joint")
        axis = base.inv().apply(d.xaxis[joint.id])
        if abs(axis[1]) > 0.05 or axis[0] <= 0:
            return
        pitch = -math.atan2(axis[0], -axis[2])
    for g in range(m.ngeom):
        if m.geom(g).name not in names:
            continue
        center = d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ m.geom_aabb[g, :3]
        yield g, base.inv().apply(center - origin), pitch


def proposals(arm, backend, goal):
    m = arm.model
    base = backend._base_rotation()
    origin = backend._state("base_position")
    fingers = [m.jnt_qposadr[i] for i in range(m.njnt) if m.joint(i).name.startswith("gripper0_")]
    if len(fingers) != 2:
        return []
    targets = sorted(_targets(arm, backend, goal, base, origin), key=lambda t: -t[1][2])
    retreat = RETREATS if goal == BLENDER else 0
    if not targets or not all(translate(arm, base, -RETREAT, 0.0) for _ in range(retreat)):
        return []
    shift = np.array([-retreat * RETREAT, 0.0, 0.0])
    solutions = []
    for g, target, pitch in targets:
        depths = (
            (0.013, 0.016, 0.011, 0.005)
            if goal == COFFEE and target[2] < 0.5
            else (0.010, 0.005, 0.016, 0.001)
        )
        tilts = (0.0, -0.23, 0.23) if goal == KETTLE else (0.26, 0.0, 0.45)
        for depth, yaw, tilt in product(depths, (0.0, math.pi / 2, -math.pi / 2), tilts):
            phases = list(route(target - shift, pitch, over=goal == KETTLE, depth=depth, yaw=yaw, tilt=tilt))
            move = solve_fixture(
                arm,
                None,
                fingers,
                base,
                origin + base.apply(shift),
                phases,
                0.0,
                operator="press_control",
                button=g,
            )
            if move is None:
                continue
            move.update(
                fixture=FIXTURES[goal],
                geometry=dict(
                    position=target.tolist(), angle_rad=pitch, offset_m=depth, tilt_rad=tilt, yaw_rad=yaw
                ),
            )
            if retreat:
                move["base_retreat_m"] = retreat * RETREAT
            solutions.append(
                dict(
                    moves=[move],
                    frame="world",
                    scope="control_press_ik_and_keyframe_contacts",
                    pending=["continuous_swept_volume", "button_contact", goal],
                )
            )
            if len(solutions) == 3:
                return solutions
    return solutions
