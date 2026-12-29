"""Public, closed-loop grounding of the explicit LIBERO drawer program."""

from __future__ import annotations

import math

import numpy as np

from ..harness.adapters.libero_language import drawer

DRAWER_PATH = ("locate", "move_to_pose", "set_gripper", "move_to_pose")


def open_drawer(ctx):
    """Plan each action from a public handle estimate. Refuse on ambiguous observations."""
    handle = ctx.call("locate", query=drawer(ctx.obs["instruction"]))
    if handle["status"] != "success":
        return handle["status"]
    xyz = np.array(handle["position"])
    orientation = [math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0]

    def servo(offset, grip, speed):
        return ctx.call(
            "move_to_pose",
            position=(xyz + offset).tolist(),
            quaternion_wxyz=orientation,
            grip=grip,
            max_steps=60,
            step_m=speed,
        )

    for approach in ([0, 0.14, 0.07], [0, 0.055, 0], [0, -0.005, 0]):
        result = servo(approach, "open", 0.023)
        if result["status"] != "success":
            return result["status"]
    grip = ctx.call("set_gripper", grip="closed", max_steps=8)
    if grip["status"] != "success":
        return grip["status"]
    pull = servo([0, 0.18, 0], "closed", 0.016)
    return "uncertain" if pull["status"] == "success" else pull["status"]
