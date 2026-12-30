"""Mixed primitive and skill program for ordered tabletop manipulation."""

from __future__ import annotations

import math

from ..harness.contracts import Program
from ..harness.registry import registry_id
from .regression import public_goal

PULL_AND_CARRY = (
    "locate",
    "move_to_pose",
    "move_to_pose",
    "move_to_pose",
    "set_gripper",
    "move_to_pose",
    "set_gripper",
    "move_to_pose",
    "carry",
)


def candidate(goal, profile, specs, models):
    if (
        goal == "open_then_place"
        and profile == "robot_rgbd"
        and set(PULL_AND_CARRY) <= specs.keys()
        and "query:text" in specs["locate"].inputs
    ):
        yield Program(goal, PULL_AND_CARRY, profile, registry_id(specs, models), retry_limit=0)


def pull_and_carry(session):
    """Recompute the approach from public depth and check retention during the pull."""
    instruction = session.observe()["instruction"].lower()
    if (
        session.describe()["profile"] != "robot_rgbd"
        or public_goal(instruction, "libero_classic") != "open_then_place"
        or "middle drawer" not in instruction
    ):
        raise ValueError("Program requires an ordered middle drawer instruction and depth")
    names = iter(PULL_AND_CARRY)

    def call(**args):
        return session.act([{"tool": next(names), "arguments": args}])[0]

    handle = call(query="middle drawer")
    if handle["status"] != "success":
        return
    origin = handle["position"]

    def move(y, z, grip, speed):
        return call(
            position=[origin[0], origin[1] + y, origin[2] + z],
            quaternion_wxyz=[math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0],
            grip=grip,
            step_m=speed,
            max_steps=46,
        )

    for y, z in ((0.14, 0.07), (0.055, 0), (-0.005, 0)):
        if move(y, z, "open", 0.049)["status"] != "success":
            return
    if call(grip="closed", max_steps=8)["status"] != "success":
        return
    pull = move(0.161, 0, "closed", 0.036)
    if pull["status"] != "success":
        return
    # A retained handle is a prerequisite for proceeding. Only the verifier can
    # establish the ordered goal. Always release and clear the handle first.
    held = 0.01 < pull["measurements"]["gripper_width_m"] < 0.04
    if call(grip="open", max_steps=10)["status"] != "success":
        return
    if move(0.27, 0.07, "open", 0.05)["status"] != "success" or not held:
        return
    call(object="bowl", target="plate", use_segment=False)
    session.finish()
