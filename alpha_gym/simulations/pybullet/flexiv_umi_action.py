"""Native Hive UMI dual-arm action codec and SE(3) composition helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from alpha_gym.scenes.spec import canonicalize_quat_wxyz
from alpha_gym.simulations.runtime_v2 import ActionCommand, RuntimeContractError

ACTION_CONTRACT = "umi_dual_relative_tcp_rot6d_gripper_norm_v1"
ACTION_FRAME: Literal["ee"] = "ee"
ARM_ORDER = ("right", "left")
ARM_DIM = 10
ACTION_DIM = 20
ROT6D_IDENTITY = np.asarray((1.0, 0.0, 0.0, 0.0, 1.0, 0.0), dtype=np.float64)


@dataclass(frozen=True)
class UMIArmAction:
    """One arm's decoded, safety-bounded relative TCP command."""

    translation_tcp_m: np.ndarray
    rotation_tcp: np.ndarray
    gripper_width_normalized: float
    translation_scale: float = 1.0
    rotation_scale: float = 1.0
    gripper_clipped: bool = False


@dataclass(frozen=True)
class UMIDualAction:
    """Right-then-left action ordering used by Hive UMI Policy."""

    right: UMIArmAction
    left: UMIArmAction

    def arm(self, name: str) -> UMIArmAction:
        if name == "right":
            return self.right
        if name == "left":
            return self.left
        raise KeyError(name)


def rotation_6d_to_matrix(value: np.ndarray) -> np.ndarray:
    """Decode the first two matrix columns with the Hive UMI Gram-Schmidt rule."""

    value = np.asarray(value, dtype=np.float64).reshape(6)
    if not np.isfinite(value).all():
        raise RuntimeContractError("rotation-6D value must be finite")
    first = value[:3]
    second = value[3:]
    first_norm = float(np.linalg.norm(first))
    if first_norm < 1e-8:
        raise RuntimeContractError("rotation-6D first column is degenerate")
    x_axis = first / first_norm
    second_orthogonal = second - float(np.dot(x_axis, second)) * x_axis
    second_norm = float(np.linalg.norm(second_orthogonal))
    if second_norm < 1e-8:
        raise RuntimeContractError("rotation-6D columns are collinear")
    y_axis = second_orthogonal / second_norm
    z_axis = np.cross(x_axis, y_axis)
    return np.stack((x_axis, y_axis, z_axis), axis=1)


def matrix_to_quat_wxyz(matrix: np.ndarray) -> np.ndarray:
    """Convert a proper rotation matrix to a canonical scalar-first quaternion."""

    matrix = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quat = np.asarray(
            (
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ),
            dtype=np.float64,
        )
    else:
        diagonal = np.diag(matrix)
        index = int(np.argmax(diagonal))
        if index == 0:
            scale = math.sqrt(max(0.0, 1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])) * 2.0
            quat = np.asarray(
                (
                    (matrix[2, 1] - matrix[1, 2]) / scale,
                    0.25 * scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                ),
                dtype=np.float64,
            )
        elif index == 1:
            scale = math.sqrt(max(0.0, 1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])) * 2.0
            quat = np.asarray(
                (
                    (matrix[0, 2] - matrix[2, 0]) / scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    0.25 * scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                ),
                dtype=np.float64,
            )
        else:
            scale = math.sqrt(max(0.0, 1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])) * 2.0
            quat = np.asarray(
                (
                    (matrix[1, 0] - matrix[0, 1]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                    0.25 * scale,
                ),
                dtype=np.float64,
            )
    norm = float(np.linalg.norm(quat))
    if norm < 1e-12:
        raise RuntimeContractError("rotation matrix produced a zero quaternion")
    return canonicalize_quat_wxyz(quat / norm)


def quat_wxyz_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    # Runtime V2 state arrays are deliberately read-only.  Normalization must
    # therefore happen on an owned buffer instead of mutating the caller's
    # quaternion view in place.
    quaternion = np.array(quaternion, dtype=np.float64, copy=True).reshape(4)
    quaternion /= max(float(np.linalg.norm(quaternion)), 1e-12)
    w, x, y, z = quaternion
    return np.asarray(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
            (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
            (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def _bounded_rotation(matrix: np.ndarray, max_angle_rad: float) -> tuple[np.ndarray, float]:
    quaternion = matrix_to_quat_wxyz(matrix)
    cosine = float(np.clip(quaternion[0], -1.0, 1.0))
    angle = 2.0 * math.acos(cosine)
    if angle <= max_angle_rad + 1e-12:
        return matrix, 1.0
    vector_norm = float(np.linalg.norm(quaternion[1:]))
    if vector_norm < 1e-12:
        return np.eye(3, dtype=np.float64), 0.0
    axis = quaternion[1:] / vector_norm
    half = max_angle_rad / 2.0
    bounded = np.concatenate(([math.cos(half)], axis * math.sin(half)))
    return quat_wxyz_to_matrix(bounded), max_angle_rad / angle


def decode_umi_action(
    command: ActionCommand | np.ndarray,
    *,
    max_translation_delta_m: float = 0.05,
    max_rotation_delta_rad: float = 0.35,
) -> UMIDualAction:
    """Decode and norm-limit a native 20-D Hive UMI policy action."""

    if isinstance(command, ActionCommand):
        if command.contract != ACTION_CONTRACT:
            raise RuntimeContractError(f"expected contract {ACTION_CONTRACT!r}, got {command.contract!r}")
        if command.frame != ACTION_FRAME:
            raise RuntimeContractError(f"expected end-effector-frame action, got {command.frame!r}")
        values = command.values
    else:
        values = np.asarray(command, dtype=np.float64)
    if values.shape != (ACTION_DIM,) or not np.isfinite(values).all():
        raise RuntimeContractError(f"expected finite action shape ({ACTION_DIM},), got {values.shape}")

    def _arm(start: int) -> UMIArmAction:
        translation = values[start : start + 3].copy()
        translation_norm = float(np.linalg.norm(translation))
        translation_scale = min(1.0, max_translation_delta_m / max(translation_norm, 1e-12))
        translation *= translation_scale
        rotation = rotation_6d_to_matrix(values[start + 3 : start + 9])
        rotation, rotation_scale = _bounded_rotation(rotation, max_rotation_delta_rad)
        requested_gripper = float(values[start + 9])
        gripper = float(np.clip(requested_gripper, 0.0, 1.0))
        return UMIArmAction(
            translation_tcp_m=translation,
            rotation_tcp=rotation,
            gripper_width_normalized=gripper,
            translation_scale=translation_scale,
            rotation_scale=rotation_scale,
            gripper_clipped=not math.isclose(requested_gripper, gripper, abs_tol=1e-12),
        )

    return UMIDualAction(right=_arm(0), left=_arm(ARM_DIM))


def encode_umi_action(action: UMIDualAction) -> ActionCommand:
    values: list[float] = []
    for name in ARM_ORDER:
        arm = action.arm(name)
        values.extend(np.asarray(arm.translation_tcp_m, dtype=np.float64).reshape(3))
        rotation = np.asarray(arm.rotation_tcp, dtype=np.float64).reshape(3, 3)
        values.extend(rotation[:, 0])
        values.extend(rotation[:, 1])
        values.append(float(arm.gripper_width_normalized))
    return ActionCommand(np.asarray(values, dtype=np.float64), ACTION_CONTRACT, ACTION_FRAME)


def compose_tcp_relative(pose_wxyz: np.ndarray, action: UMIArmAction) -> np.ndarray:
    """Apply ``inv(T_t) @ T_t1`` semantics to a world-frame TCP pose."""

    pose = np.asarray(pose_wxyz, dtype=np.float64).reshape(7)
    current_rotation = quat_wxyz_to_matrix(pose[3:])
    target_position = pose[:3] + current_rotation @ action.translation_tcp_m
    target_rotation = current_rotation @ action.rotation_tcp
    return np.concatenate((target_position, matrix_to_quat_wxyz(target_rotation)))


def hold_umi_action(
    *,
    right_gripper_normalized: float = 0.0,
    left_gripper_normalized: float = 0.0,
) -> ActionCommand:
    values = np.zeros(ACTION_DIM, dtype=np.float64)
    values[3:9] = ROT6D_IDENTITY
    values[9] = float(right_gripper_normalized)
    values[13:19] = ROT6D_IDENTITY
    values[19] = float(left_gripper_normalized)
    return ActionCommand(values, ACTION_CONTRACT, ACTION_FRAME)


__all__ = [
    "ACTION_CONTRACT",
    "ACTION_DIM",
    "ACTION_FRAME",
    "ARM_DIM",
    "ARM_ORDER",
    "ROT6D_IDENTITY",
    "UMIArmAction",
    "UMIDualAction",
    "compose_tcp_relative",
    "decode_umi_action",
    "encode_umi_action",
    "hold_umi_action",
    "matrix_to_quat_wxyz",
    "quat_wxyz_to_matrix",
    "rotation_6d_to_matrix",
]
