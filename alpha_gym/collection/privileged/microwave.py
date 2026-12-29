"""Compute a stop-button press with a detached PandaOmron model."""

from __future__ import annotations

from itertools import product

import numpy as np

from .mobile import _Arm


def candidates(env, world):
    """Check the exact control surface, closed hand, approach, press and release."""
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    backend = env._backend
    if env.case.task_id != "TurnOffMicrowave":
        return []
    if not np.array_equal(world["qpos"], backend._sim.data.qpos):
        raise ValueError("Stale microwave state")
    fixture = backend._native.unwrapped.env.microwave
    if not fixture.get_state()["turned_on"]:
        return []
    arm = _Arm(backend, world)
    model, data = arm.model, arm.data
    name = fixture.name + "_stop_button"
    button = model.geom(name).id
    surface = data.geom_xpos[button].copy()
    rotation = backend._base_rotation()
    # The hand must travel into the surface, away from the arm base.
    axes = data.geom_xmat[button].reshape(3, 3)
    normal = axes[:, np.argmin(model.geom_size[button])].copy()
    forward = rotation.apply([1.0, 0.0, 0.0])
    if normal @ forward < 0:
        normal *= -1
    if normal @ forward < 0.98:
        return []
    home = arm.home.copy()
    for index in range(model.njnt):
        if model.joint(index).name.startswith("gripper0_"):
            home[model.jnt_qposadr[index]] = 0.0
    found = []
    down = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    for pitch, yaw in product((-np.pi / 2, -1.3, -1.08, -1.76), (0.0, np.pi / 2, -np.pi / 2)):
        attitude = (
            rotation * Rotation.from_euler("y", pitch) * Rotation.from_euler("z", yaw)
        ).as_matrix() @ down
        poses = [surface - 0.10 * normal, surface + 0.009 * normal, surface - 0.196 * normal - [0, 0, 0.047]]
        data.qpos[:] = home
        path = []
        for i, point in enumerate(poses):
            q = arm.reach(point, attitude)
            if q is None or arm.collision(fixture.name if i == 1 else "no_allowed_contact"):
                break
            path.append(q.tolist())
        if len(path) != len(poses):
            continue
        move = dict(
            operator="press_stop",
            object=name,
            arm="right",
            source=poses[0].tolist(),
            target=surface.tolist(),
            waypoints=[p.tolist() for p in poses],
            joint_waypoints=path,
            orientation_matrices=[attitude.tolist() for _ in poses],
            geometry=dict(normal=normal.tolist(), fixture=fixture.name),
        )
        found.append(
            dict(
                moves=[move],
                frame="world",
                scope="joint_limited_pose_ik_and_keyframe_contacts",
                pending=["continuous_swept_volume", "button_contact", "gripper_retreat", "microwave_off"],
            )
        )
        if len(found) == 3:
            break
    return found
