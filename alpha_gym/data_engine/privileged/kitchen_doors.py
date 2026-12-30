"""Refine articulated kitchen goals against a detached PandaOmron and hinge.

Use the exact hinge and opening at reset. Each sampled keyframe is solved
sequentially with the object joint updated along the predicted sweep. This
is a kinematic proposal. The applied trajectory still needs contact dynamics
and independent task verification on a fresh native reset.
"""

from __future__ import annotations

import re
from itertools import product

import numpy as np

from ..harness.adapters.kitchen_burner import ON as BURNER_ON
from ..harness.adapters.kitchen_doors import spout_arc, spout_side, sweep
from ..harness.adapters.kitchen_pull import GOALS as FLOOR_HANDLES
from ..harness.adapters.kitchen_slide import CLOSE as SLIDE_CLOSE
from ..harness.adapters.kitchen_slide import OPEN as SLIDE_OPEN
from . import (
    kitchen_appliance,
    kitchen_counter_door,
    kitchen_mechanism,
    kitchen_oven_dial,
    kitchen_temperature,
)
from .mobile import _Arm

PULL_GOALS = (*FLOOR_HANDLES, kitchen_counter_door.OPEN)
TASKS = {
    "OpenToasterOvenDoor": kitchen_counter_door.TASK,
    "AdjustWaterTemperature": kitchen_temperature.TASK,
    **kitchen_appliance.TASKS,
    **kitchen_mechanism.TASKS,
    **kitchen_oven_dial.TASKS,
    "TurnOnStove": (BURNER_ON, "knob", "burner"),
    "CloseFridgeDrawer": (SLIDE_CLOSE, "fridge_drawer0_joint", "fridge_drawer"),
    "OpenFridgeDrawer": (SLIDE_OPEN, "fridge_drawer0_joint", "fridge_drawer"),
    "OpenOven": ("oven_open", "door_joint", "oven"),
    "OpenDishwasher": ("dishwasher_open", "door_joint", "dishwasher"),
    "CloseMicrowave": ("microwave_closed", "microjoint", "microwave"),
    "CloseDishwasher": ("dishwasher_closed", "door_joint", "dishwasher"),
    "CloseOven": ("oven_closed", "door_joint", "oven"),
    "TurnOffSinkFaucet": ("faucet_off", "handle_joint", "faucet"),
    "TurnSinkSpout": ("spout_turned", "spout_joint", "spout"),
}


def _samples(goal, pivot):
    if goal == "spout_turned":
        if pivot[2] < 0.444:
            return product((0.182, 0.168, 0.155), (-0.57, -0.76, -1.07), (0.0, 1.57, -1.57), (0.008,))
        pitches = (-0.95, -1.25, -0.64, -1.50)
        return product((0.125, 0.105, 0.14), pitches, (0.0, np.pi / 2, -np.pi / 2), (0.026, 0.014))
    if goal == "microwave_closed":
        return product(
            (0.24, 0.33, 0.20),
            (-2.4, -2.7, -2.15, -1.95, -np.pi / 2),
            (np.pi / 2, 0.0, -np.pi / 2),
            (0.18, 0.168, 0.145, 0.19),
        )
    if goal == "faucet_off":
        return product((0.053, 0.034, 0.064), (-1.27, -1.1, -1.48), (0.0, np.pi / 2), (0.006, 0.015, 0.024))
    if goal == "dishwasher_closed":
        radii: tuple[float, ...] = (
            (0.625, 0.64, 0.605, 0.655, 0.575, 0.67, 0.55)
            if pivot[2] < -0.555
            else (0.477, 0.495, 0.505, 0.452, 0.42, 0.52)
        )
        return product(
            radii,
            (-1.30, -1.48, -0.89, -0.56, -1.77),
            (0.0, np.pi / 2, -np.pi / 2),
            (0.194, 0.146, 0.111, 0.222),
        )
    radii = (0.36, 0.39, 0.33, 0.42)
    pitches = (-0.89, -1.3, -0.56, -1.57)
    return product(radii, pitches, (0.0, np.pi / 2, -np.pi / 2), (0.139, 0.185, 0.086))


def drawer_joint(names):
    """RoboCasa rack -1 selects the first reverse-sorted fridge drawer, independent of joint order."""
    if not names or not all(
        isinstance(k, str) and re.fullmatch(r".+_fridge_drawer[0-9]+_joint", k) for k in names
    ):
        return None
    if len(set(names)) != len(names) or len({k.rsplit("_fridge_drawer", 1)[0] for k in names}) != 1:
        return None
    return max(names)


def _joint(backend, arm, name):
    native = backend._native.unwrapped.env
    fixture = native.init_robot_base_ref
    if not hasattr(fixture, "name"):
        fixture = native.get_fixture(fixture)
    if name == "fridge_drawer0_joint":
        # The freezer and the lower of two produce drawers can both
        # be in the same model. Bind the exact rack used by the task.
        target = fixture._get_drawer_joints(compartment="fridge", drawer_rack_index=-1)
        joint = drawer_joint(fixture._get_drawer_joints(compartment="fridge"))
        if not joint or list(target) != [joint] or not joint.startswith(fixture.name + "_"):
            return None
        return arm.model.joint(joint).id
    ids = [
        i
        for i in range(arm.model.njnt)
        if arm.model.joint(i).name.startswith(fixture.name + "_")
        and arm.model.joint(i).name.endswith("_" + name)
    ]
    return ids[0] if len(ids) == 1 else None


def _under_panel(pivot, angle, r, pitch, yaw, height):
    """Enter below the panel, then pitch upward so the elbow clears the open door."""
    x, y, z = pivot
    yield [0.30, 0.20, 0.49], -0.89, 0.0, 52, angle
    yield [x - r, y + 0.145, 0.56], -np.pi / 2, 0.0, 52, angle
    yield [x - r, y + 0.145, z - height], pitch, yaw, 52, angle
    for a in np.linspace(angle - 0.18, -0.035, 9):
        yield [x + r * np.sin(a), y - r * np.cos(a), z - height], pitch, yaw, 22, float(np.clip(a, angle, 0))


def candidates(env, world, goal):
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    task = TASKS.get(env.case.task_id)
    if not task or task[0] != goal:
        return []
    backend = env._backend
    if not np.array_equal(world["qpos"], backend._sim.data.qpos):
        raise ValueError("Stale articulated fixture state")
    arm = _Arm(backend, world)
    if goal == kitchen_counter_door.OPEN:
        return kitchen_counter_door.proposals(arm, backend)
    if goal in kitchen_appliance.CONTROLS:
        return kitchen_appliance.proposals(arm, backend, goal)
    if goal in kitchen_mechanism.JOINTS:
        return kitchen_mechanism.proposals(arm, backend, goal)
    if goal in kitchen_oven_dial.JOINTS:
        return kitchen_oven_dial.proposals(arm, backend, goal, env.observe()["instruction"])
    if goal == BURNER_ON:
        from .kitchen_burner import proposals as turn

        return turn(arm, backend, env.observe()["instruction"])
    m, d = arm.model, arm.data
    joint = _joint(backend, arm, task[1])
    if joint is None:
        return []
    if goal in (SLIDE_CLOSE, SLIDE_OPEN):
        from .kitchen_slide import proposals as slide

        if m.jnt_type[joint] != arm.mj.mjtJoint.mjJNT_SLIDE:
            return []
        base = backend._base_rotation()
        origin = backend._state("base_position")
        witnesses = slide(
            arm, joint, base, origin, base.inv().apply(d.xaxis[joint]), task[2], opening=goal == SLIDE_OPEN
        )
        names = backend._native.unwrapped.env.fridge._get_drawer_joints(compartment="fridge")
        for witness in witnesses:
            witness["moves"][0]["drawer_joints"] = sorted(names)
        return witnesses
    if m.jnt_type[joint] != arm.mj.mjtJoint.mjJNT_HINGE:
        return []
    body = m.body(m.jnt_bodyid[joint]).name
    q = m.jnt_qposadr[joint]
    angle = float(d.qpos[q])
    base = backend._base_rotation()
    origin = backend._state("base_position")
    pivot = base.inv().apply(d.xanchor[joint] - origin)
    axis = base.inv().apply(d.xaxis[joint])
    if goal in PULL_GOALS:
        from .kitchen_pull import proposals

        return proposals(arm, joint, base, origin, pivot, axis, goal, task[2])
    expected = {"microwave_closed": [0, 0, 1], "faucet_off": [1, 0, 0]}.get(goal, [0, -1, 0])
    direction = None
    if goal == "spout_turned":
        expected = [0, 0, 1]
        if abs(angle) > 0.05:
            return []
        direction = spout_side(env.observe()["instruction"])
        # At the end of the curved pipe the relevant contact surface can
        # be several centimetres above the pivot, depending on the mixer.
        centers = []
        for k in np.flatnonzero((m.geom_bodyid == m.jnt_bodyid[joint]) & (m.geom_contype != 0)):
            center = d.geom_xpos[k] + d.geom_xmat[k].reshape(3, 3) @ m.geom_aabb[k, :3]
            relative = base.inv().apply(center - origin)
            extent = abs((base.inv().as_matrix() @ d.geom_xmat[k].reshape(3, 3))[0]) @ m.geom_aabb[k, 3:]
            if relative[0] + extent > pivot[0] - 0.15 and relative[0] - extent < pivot[0] - 0.061:
                centers.append(relative)
        if not centers:
            return []
        crest = max(c[2] for c in centers)
        # Several mixers bend sideways before the outlet. Centre the
        # approach on the contact band, away from the valve underneath.
        pivot[1] = min(centers, key=lambda c: abs(pivot[0] - c[0] - 0.125))[1]
        pivot[2] = crest - (0.022 if crest < 0.45 else 0.009)
    if goal == kitchen_temperature.GOAL:
        direction = kitchen_temperature.direction(env.observe()["instruction"], angle)
        if not direction:
            return []
    if np.dot(expected, axis) < 0.985 or (not direction and abs(angle) < 0.1):
        return []
    home = arm.home.copy()
    for j in range(m.njnt):
        if m.joint(j).name.startswith("gripper0_"):
            home[m.jnt_qposadr[j]] = 0.0
    found = []
    down = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    variants = (
        kitchen_temperature.samples(direction)
        if goal == kitchen_temperature.GOAL
        else ((*params, 0.0) for params in _samples(goal, pivot))
    )
    for r, pitch, yaw, offset, roll in variants:
        if goal == kitchen_temperature.GOAL:
            route = list(kitchen_temperature.stroke(pivot, angle, direction, r, pitch, yaw, offset))
        elif direction:
            route = list(spout_arc(pivot, direction, radius=r, pitch=pitch, yaw=yaw, lead=offset))
        elif goal == "microwave_closed":
            route = list(_under_panel(pivot, angle, r, pitch, yaw, offset))
        else:
            route = list(sweep(goal, pivot, angle, radius=r, pitch=pitch, yaw=yaw, lateral=offset))
        poses = [origin + base.apply(point) for point, *_ in route]
        d.qpos[:] = home
        path = []
        attitudes = []
        mount = base * Rotation.from_euler("x", roll) if roll else base
        for i, point in enumerate(poses):
            attitude = (
                mount * Rotation.from_euler("y", route[i][1]) * Rotation.from_euler("z", route[i][2])
            ).as_matrix() @ down
            d.qpos[q] = route[i][4]
            joints = arm.reach(point, attitude)
            if joints is None or arm.collision(body if i >= 2 else "no_allowed_contact"):
                break
            path.append(joints.tolist())
            attitudes.append(attitude.tolist())
        if len(path) != len(poses):
            continue
        move = dict(
            operator="sweep_hinge",
            **({"direction": direction} if direction else {}),
            fixture=task[2],
            object=m.joint(joint).name,
            arm="right",
            source=poses[0].tolist(),
            target=poses[-1].tolist(),
            waypoints=[p.tolist() for p in poses],
            orientation_matrices=attitudes,
            joint_waypoints=path,
            steps=[s[3] for s in route],
            geometry=dict(axis=axis.tolist(), opening_rad=angle, radius_m=r),
        )
        found.append(
            dict(
                moves=[move],
                frame="world",
                scope="articulated_pose_ik_and_keyframe_contacts",
                pending=["continuous_swept_volume", "fixture_contact", goal],
            )
        )
        if len(found) == 3:
            break
    return found
