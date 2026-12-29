"""Explicit policy inputs. Unknown fields never reach the provider process."""

from __future__ import annotations

import numpy as np

CAMERAS = {
    "dual_franka": ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"),
    "libero_classic": ("agentview", "robot0_eye_in_hand"),
    "libero_pro": ("agentview", "robot0_eye_in_hand"),
    "behavior_1k": ("head", "left_wrist", "right_wrist"),
    "robocasa365": ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"),
}
LIBERO = {"robot0_joint_pos": 7, "robot0_eef_pos": 3, "robot0_eef_quat": 4, "robot0_gripper_qpos": 2}
KITCHEN = {
    "gripper_qpos": 2,
    "base_position": 3,
    "base_rotation": 4,
    "end_effector_position_relative": 3,
    "end_effector_rotation_relative": 4,
}


def vector(value, n):
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu" or raw.shape != (n,) or not np.isfinite(raw).all():
        raise ValueError("Invalid proprioceptive measurement")
    return raw.copy()


def proprioception(name, value):
    if name not in CAMERAS:
        raise ValueError("Unknown robot")
    if name in ("behavior_1k", "dual_franka"):
        return vector(value, 61 if name == "behavior_1k" else 16)
    keys = KITCHEN.copy() if name == "robocasa365" else LIBERO.copy()
    if name == "libero_pro":
        keys.update(robot0_joint_pos_cos=7, robot0_joint_pos_sin=7, robot0_gripper_qvel=2, robot0_joint_vel=7)
    return {k: vector(value[k], length) for k, length in keys.items()}


def public_measurements(name, value):
    """Reject unprojected input at both raw admission and training read time."""
    measured = proprioception(name, value)
    if isinstance(measured, dict) and measured.keys() != value.keys():
        raise ValueError("Nonpolicy measurements")
    if name == "robocasa365" and (
        not np.array_equal(measured["base_position"], [0, 0, 0])
        or not np.array_equal(measured["base_rotation"], [0, 0, 0, 1])
    ):
        raise ValueError("Kitchen world localization is private")
    return measured
