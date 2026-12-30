"""Grasp alternatives for bottom-hinged doors on a detached robot model."""

from __future__ import annotations

import math
from itertools import product

import numpy as np

from ..harness.adapters.kitchen_pull import arc


def _rail(arm, joint, base, origin, pivot):
    """Find a collidable horizontal bar distinct from the broad door panel."""
    model, data = arm.model, arm.data
    bars = []
    frame = base.inv()
    collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    for k in np.flatnonzero((model.geom_bodyid == model.jnt_bodyid[joint]) & collidable):
        rotation = data.geom_xmat[k].reshape(3, 3)
        center = frame.apply(data.geom_xpos[k] + rotation @ model.geom_aabb[k, :3] - origin)
        extents = abs(frame.as_matrix() @ rotation) @ model.geom_aabb[k, 3:]
        if (
            extents[1] > 0.05
            and extents[2] < 0.04
            and center[0] < pivot[0] - 0.007
            and center[2] > pivot[2] + 0.15
        ):
            bars.append((center, extents))
    return min(bars, key=lambda entry: entry[0][0], default=None)


def solve_fixture(arm, joint, fingers, base, origin, phases, half_width, *, operator, button=None):
    """Solve all wrist poses on one detached arm, allowing only the intended contacts."""
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    model, data = arm.model, arm.data
    if (button is None) == (joint is None):
        raise ValueError("Expected a single articulated joint or button")
    contact: tuple[str, ...]
    if button is None:
        body = model.body(model.jnt_bodyid[joint]).name
        target = model.joint(joint).name
        contact = ("align", "grasp", "pull", "turn", "release", "retreat", "push")
    else:
        body = model.body(model.geom_bodyid[button]).name
        target = model.geom(button).name
        contact = ("press",)
    down = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    poses = []
    rotations = []
    path = []
    data.qpos[:] = arm.home
    for step in phases:
        point = origin + base.apply(step.position)
        rot = (
            base * Rotation.from_euler("y", step.pitch) * Rotation.from_euler("z", step.yaw)
        ).as_matrix() @ down
        if joint is not None:
            data.qpos[model.jnt_qposadr[joint]] = step.joint_position
        width = half_width if step.name in ("grasp", "pull", "turn") else (0.001 if step.closed else 0.039)
        data.qpos[fingers] = [width, -width]
        joints = arm.reach(point, rot)
        allowed = body if step.name in contact else "no_allowed_contact"
        if joints is None or arm.collision(allowed):
            return None
        poses.append(point.tolist())
        rotations.append(rot.tolist())
        path.append(joints.tolist())
    return dict(
        operator=operator,
        object=target,
        arm="right",
        source=poses[0],
        target=poses[-1],
        waypoints=poses,
        orientation_matrices=rotations,
        joint_waypoints=path,
        steps=[s.steps for s in phases],
        controls=[dict(name=s.name, closed=s.closed, hold=s.hold) for s in phases],
    )


def proposals(arm, joint, base, origin, pivot, axis, goal, fixture):
    model = arm.model
    angle = float(arm.home[model.jnt_qposadr[joint]])
    stop = float(model.jnt_range[joint, 1])
    if abs(angle) > 0.025 or not 0.35 < stop < 1.65 or np.dot(axis, [0, -1, 0]) < 0.985:
        return []
    rail = _rail(arm, joint, base, origin, pivot)
    fingers = [model.jnt_qposadr[j] for j in range(model.njnt) if model.joint(j).name.startswith("gripper0_")]
    if rail is None or len(fingers) != 2:
        return []
    bar, extent = rail
    samples = product(
        (-0.48, -0.28, -0.60, 0.0),
        (-math.pi / 2, -1.36, -1.82),
        (math.pi / 2, -math.pi / 2),
        (0.003, -0.003),
        (1.0, 0.67, 0.0),
    )
    found = []
    for offset, pitch, yaw, depth, tilt in samples:
        center = bar.copy()
        center[1] += offset * math.copysign(extent[1], bar[1])
        yaw = yaw if bar[1] > 0 else -yaw
        phases = list(
            arc(goal, pivot, center, start=angle, stop=stop, pitch=pitch, yaw=yaw, depth=depth, tilt=tilt)
        )
        move = solve_fixture(arm, joint, fingers, base, origin, phases, extent[2], operator="pull_handle")
        if move is None:
            continue
        move.update(
            fixture=fixture,
            geometry=dict(
                axis=axis.tolist(),
                opening_rad=angle,
                handle=bar.tolist(),
                predicted_angles=[s.joint_position for s in phases],
            ),
        )
        found.append(
            dict(
                moves=[move],
                frame="world",
                scope="articulated_pose_ik_and_keyframe_contacts",
                pending=["continuous_swept_volume", "handle_friction", goal],
            )
        )
        if len(found) == 3:
            break
    return found
