"""Canonical dual-Franka Cartesian action codec and SE(3) utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from alpha_gym.scenes.spec import canonicalize_quat_wxyz
from alpha_gym.simulations.runtime_v2 import ActionCommand, RuntimeContractError

ACTION_CONTRACT = "dual_franka_world_delta_rotvec_width_m_v1"
ACTION_DIM = 14


@dataclass(frozen=True)
class ArmCartesianAction:
    translation_delta_m: np.ndarray
    rotation_delta_rad: np.ndarray
    gripper_width_m: float


@dataclass(frozen=True)
class DualCartesianAction:
    left: ArmCartesianAction
    right: ArmCartesianAction

    def arm(self, name: str) -> ArmCartesianAction:
        if name == "left":
            return self.left
        if name == "right":
            return self.right
        raise KeyError(name)


def encode_action(action: DualCartesianAction) -> ActionCommand:
    values: list[float] = []
    for arm in (action.left, action.right):
        values.extend(np.asarray(arm.translation_delta_m, dtype=np.float64).reshape(3))
        values.extend(np.asarray(arm.rotation_delta_rad, dtype=np.float64).reshape(3))
        values.append(float(arm.gripper_width_m))
    return ActionCommand(np.asarray(values, dtype=np.float64), ACTION_CONTRACT, "world")


def decode_action(
    command: ActionCommand | np.ndarray,
    *,
    max_translation_delta_m: float = 0.05,
    max_rotation_delta_rad: float = 0.15,
) -> DualCartesianAction:
    if isinstance(command, ActionCommand):
        if command.contract != ACTION_CONTRACT:
            raise RuntimeContractError(f"expected contract {ACTION_CONTRACT!r}, got {command.contract!r}")
        if command.frame != "world":
            raise RuntimeContractError(f"expected world-frame action, got {command.frame!r}")
        values = command.values
    else:
        values = np.asarray(command, dtype=np.float64)
    if values.shape != (ACTION_DIM,) or not np.isfinite(values).all():
        raise RuntimeContractError(f"expected finite action shape ({ACTION_DIM},), got {values.shape}")

    def _arm(start: int) -> ArmCartesianAction:
        translation = values[start : start + 3].copy()
        rotation = values[start + 3 : start + 6].copy()
        width = float(values[start + 6])
        if np.any(np.abs(translation) > max_translation_delta_m + 1e-9):
            raise RuntimeContractError("translation delta exceeds configured per-axis limit")
        if np.any(np.abs(rotation) > max_rotation_delta_rad + 1e-9):
            raise RuntimeContractError("rotation delta exceeds configured per-axis limit")
        if not 0.0 <= width <= 0.080001:
            raise RuntimeContractError("gripper width must be in [0, 0.08] meters")
        return ArmCartesianAction(translation, rotation, float(np.clip(width, 0.0, 0.08)))

    return DualCartesianAction(_arm(0), _arm(7))


def quat_multiply_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.asarray(a, dtype=np.float64).reshape(4)
    bw, bx, by, bz = np.asarray(b, dtype=np.float64).reshape(4)
    result = np.asarray(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dtype=np.float64,
    )
    result /= max(float(np.linalg.norm(result)), 1e-12)
    return canonicalize_quat_wxyz(result)


def rotvec_to_quat_wxyz(rotation_vector: np.ndarray) -> np.ndarray:
    rotation_vector = np.asarray(rotation_vector, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(rotation_vector))
    if angle < 1e-12:
        return np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float64)
    axis = rotation_vector / angle
    sine = math.sin(angle / 2.0)
    return np.asarray((math.cos(angle / 2.0), *(axis * sine)), dtype=np.float64)


def quat_inverse_wxyz(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float64).reshape(4)
    norm_sq = float(np.dot(quaternion, quaternion))
    if norm_sq < 1e-12:
        raise RuntimeContractError("cannot invert a zero quaternion")
    return (
        np.asarray(
            (quaternion[0], -quaternion[1], -quaternion[2], -quaternion[3]),
            dtype=np.float64,
        )
        / norm_sq
    )


def quat_to_rotvec_wxyz(quaternion: np.ndarray) -> np.ndarray:
    quaternion = canonicalize_quat_wxyz(np.asarray(quaternion, dtype=np.float64).reshape(4))
    quaternion /= max(float(np.linalg.norm(quaternion)), 1e-12)
    vector_norm = float(np.linalg.norm(quaternion[1:]))
    if vector_norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(vector_norm, float(quaternion[0]))
    return quaternion[1:] / vector_norm * angle


def world_rotation_delta(current_wxyz: np.ndarray, target_wxyz: np.ndarray) -> np.ndarray:
    """Rotation vector ``d`` satisfying ``target = Exp(d) * current``."""

    relative = quat_multiply_wxyz(target_wxyz, quat_inverse_wxyz(current_wxyz))
    return quat_to_rotvec_wxyz(relative)


def compose_world_delta(pose_wxyz: np.ndarray, action: ArmCartesianAction, scale: float) -> np.ndarray:
    pose = np.asarray(pose_wxyz, dtype=np.float64).reshape(7)
    position = pose[:3] + float(scale) * action.translation_delta_m
    delta_quat = rotvec_to_quat_wxyz(float(scale) * action.rotation_delta_rad)
    orientation = quat_multiply_wxyz(delta_quat, pose[3:])
    return np.concatenate((position, orientation))


def hold_action(left_width_m: float = 0.08, right_width_m: float = 0.08) -> ActionCommand:
    values = np.zeros(ACTION_DIM, dtype=np.float64)
    values[6] = float(left_width_m)
    values[13] = float(right_width_m)
    return ActionCommand(values, ACTION_CONTRACT, "world")


__all__ = [
    "ACTION_CONTRACT",
    "ACTION_DIM",
    "ArmCartesianAction",
    "DualCartesianAction",
    "compose_world_delta",
    "decode_action",
    "encode_action",
    "hold_action",
    "quat_inverse_wxyz",
    "quat_multiply_wxyz",
    "quat_to_rotvec_wxyz",
    "rotvec_to_quat_wxyz",
    "world_rotation_delta",
]
