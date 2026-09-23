"""Explicit adapters from existing bimanual policy contracts to the native 14D command."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from alpha_gym.simulations.pybullet.action import (
    ACTION_CONTRACT,
    ArmCartesianAction,
    DualCartesianAction,
    encode_action,
    quat_to_rotvec_wxyz,
)
from alpha_gym.simulations.runtime_v2 import ActionCommand, RuntimeContractError

LEGACY_CAUSAL_CONTRACT = "legacy_causal_left_first_dxyz_drpy_suction_v1"
PI05_CONTRACT = "pi05_left_first_dxyz_relative_quat_wxyz_grip_v1"
UMI_CONTRACT = "umi_right_first_dxyz_relative_rot6d_grip_v1"


@dataclass(frozen=True)
class AdaptedAction:
    command: ActionCommand
    source_contract: str
    target_contract: str
    parameters: dict[str, Any]


def _finite_vector(values: np.ndarray, size: int, contract: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise RuntimeContractError(f"{contract} requires a finite shape ({size},) vector")
    return result


def _matrix_to_rotvec(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    cosine = float(np.clip((np.trace(matrix) - 1.0) / 2.0, -1.0, 1.0))
    angle = math.acos(cosine)
    if angle < 1e-10:
        return np.zeros(3, dtype=np.float64)
    if math.pi - angle < 1e-6:
        values, vectors = np.linalg.eigh((matrix + np.eye(3)) / 2.0)
        axis = vectors[:, int(np.argmax(values))]
        return axis / np.linalg.norm(axis) * angle
    axis = np.asarray(
        (matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1])
    ) / (2.0 * math.sin(angle))
    return axis * angle


def _rpy_xyz_to_rotvec(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64)
    cx, sx = math.cos(roll), math.sin(roll)
    cy, sy = math.cos(pitch), math.sin(pitch)
    cz, sz = math.cos(yaw), math.sin(yaw)
    rotation = np.asarray(
        (
            (cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
            (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
            (-sy, cy * sx, cy * cx),
        )
    )
    return _matrix_to_rotvec(rotation)


def _rot6d_to_rotvec(rotation_6d: np.ndarray) -> np.ndarray:
    values = np.asarray(rotation_6d, dtype=np.float64).reshape(6)
    first = values[:3]
    second = values[3:]
    first_norm = float(np.linalg.norm(first))
    if first_norm < 1e-8:
        raise RuntimeContractError("rotation-6D first column is degenerate")
    first = first / first_norm
    second = second - float(np.dot(first, second)) * first
    second_norm = float(np.linalg.norm(second))
    if second_norm < 1e-8:
        raise RuntimeContractError("rotation-6D columns are collinear")
    second = second / second_norm
    third = np.cross(first, second)
    return _matrix_to_rotvec(np.column_stack((first, second, third)))


def _gripper_width(value: float, mode: Literal["width_m", "normalized_open"]) -> float:
    if mode == "width_m":
        width = float(value)
    elif mode == "normalized_open":
        if not 0.0 <= value <= 1.0:
            raise RuntimeContractError("normalized gripper value must lie in [0, 1]")
        width = 0.08 * float(value)
    else:  # pragma: no cover - Literal plus runtime fail-closed check
        raise RuntimeContractError(f"unknown gripper mode {mode!r}")
    if not 0.0 <= width <= 0.08:
        raise RuntimeContractError("gripper width must lie in [0, 0.08] m")
    return width


def adapt_legacy_causal_14d(
    values: np.ndarray,
    *,
    suction_threshold: float = 0.5,
) -> AdaptedAction:
    """Convert left-first dXYZ+dRPY+suction without guessing from dimension."""

    source = _finite_vector(values, 14, LEGACY_CAUSAL_CONTRACT)

    def arm(offset: int) -> ArmCartesianAction:
        width = 0.0 if source[offset + 6] > suction_threshold else 0.08
        return ArmCartesianAction(
            source[offset : offset + 3],
            _rpy_xyz_to_rotvec(source[offset + 3 : offset + 6]),
            width,
        )

    return AdaptedAction(
        command=encode_action(DualCartesianAction(arm(0), arm(7))),
        source_contract=LEGACY_CAUSAL_CONTRACT,
        target_contract=ACTION_CONTRACT,
        parameters={"rpy_order": "extrinsic_xyz", "suction_threshold": suction_threshold},
    )


def adapt_pi05_16d(
    values: np.ndarray,
    *,
    gripper_mode: Literal["width_m", "normalized_open"] = "width_m",
) -> AdaptedAction:
    """Convert left-first dXYZ+relative-wxyz-quaternion+gripper."""

    source = _finite_vector(values, 16, PI05_CONTRACT)

    def arm(offset: int) -> ArmCartesianAction:
        quaternion = source[offset + 3 : offset + 7]
        norm = float(np.linalg.norm(quaternion))
        if norm < 1e-8:
            raise RuntimeContractError("relative quaternion is degenerate")
        return ArmCartesianAction(
            source[offset : offset + 3],
            quat_to_rotvec_wxyz(quaternion / norm),
            _gripper_width(float(source[offset + 7]), gripper_mode),
        )

    return AdaptedAction(
        command=encode_action(DualCartesianAction(arm(0), arm(8))),
        source_contract=PI05_CONTRACT,
        target_contract=ACTION_CONTRACT,
        parameters={"quaternion_order": "wxyz", "gripper_mode": gripper_mode},
    )


def adapt_umi_20d(
    values: np.ndarray,
    *,
    gripper_mode: Literal["width_m", "normalized_open"] = "normalized_open",
) -> AdaptedAction:
    """Convert right-first UMI actions and make the arm-order swap explicit."""

    source = _finite_vector(values, 20, UMI_CONTRACT)

    def arm(offset: int) -> ArmCartesianAction:
        return ArmCartesianAction(
            source[offset : offset + 3],
            _rot6d_to_rotvec(source[offset + 3 : offset + 9]),
            _gripper_width(float(source[offset + 9]), gripper_mode),
        )

    right, left = arm(0), arm(10)
    return AdaptedAction(
        command=encode_action(DualCartesianAction(left, right)),
        source_contract=UMI_CONTRACT,
        target_contract=ACTION_CONTRACT,
        parameters={
            "source_arm_order": "right,left",
            "target_arm_order": "left,right",
            "rotation_6d": "first_two_columns",
            "gripper_mode": gripper_mode,
        },
    )


__all__ = [
    "LEGACY_CAUSAL_CONTRACT",
    "PI05_CONTRACT",
    "UMI_CONTRACT",
    "AdaptedAction",
    "adapt_legacy_causal_14d",
    "adapt_pi05_16d",
    "adapt_umi_20d",
]
