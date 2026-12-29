"""Optional CPU RRT-Connect for the Panda's unloaded approach.

Input spheres are conservative block envelopes in the active robot base frame.
Every output segment still has to pass the native safety supervisor. This service
is never used as a substitute for the constrained motion or contact checks.
"""

from __future__ import annotations

from importlib import import_module

import numpy as np


def approach(start, end, obstacles):
    vamp = import_module("vamp")
    robot, planner, settings, _ = vamp.configure_robot_and_planner_with_kwargs("panda", "rrtc")
    if list(robot.joint_names()) != [f"panda_joint{i}" for i in range(1, 8)]:
        raise ValueError("Unrecognized Panda joint order")
    scene = vamp.Environment()
    for center, radius in obstacles:
        scene.add_sphere(vamp.Sphere(center, radius))
    result = planner(list(start), list(end), scene, settings, robot.halton())
    if not result.solved:
        return None
    # Path.__getitem__ in some builds does not raise at end. Use its explicit converter.
    path = np.asarray(result.path.numpy(), dtype=float)
    if (
        path.ndim != 2
        or path.shape[1] != 7
        or len(path) < 2
        or not np.isfinite(path).all()
        or not np.allclose(path[0], start, atol=1e-5)
        or not np.allclose(path[-1], end, atol=1e-5)
    ):
        raise ValueError("Invalid VAMP endpoints")
    return path[1:-1].copy()


def obstacles(model, poses, extents):
    c, s = np.cos(model.base_yaw), np.sin(model.base_yaw)
    rotate = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return [
        ((rotate @ (np.asarray(pose[:3]) - model.base_position)).tolist(), float(size * np.sqrt(3)))
        for pose, size in zip(poses, extents, strict=True)
    ]
