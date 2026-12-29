"""LIBERO Panda arm kinematics using only public encoders and fixed link dimensions.

The seven joint transforms and the grip-site offset follow the static Panda
arm and gripper in robosuite. The world transform is calibrated at reset from
an observed pose. This is a joint-limit and pose check, not a collision test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares  # type: ignore[import-untyped]
from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

_LINKS = np.array(
    [
        [0, 0, 0.333],
        [0, 0, 0],
        [0, -0.316, 0],
        [0.0825, 0, 0],
        [-0.0825, 0.384, 0],
        [0, 0, 0],
        [0.088, 0, 0],
    ]
)
_TWISTS = Rotation.from_euler("x", np.array([0, -90, 90, 90, -90, 90, 90])[:, None], degrees=True).as_matrix()
_HAND = Rotation.from_quat([0, 0, -0.383, 0.924]).as_matrix()
_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


def _vector(value, n: int) -> np.ndarray:
    a = np.asarray(value)
    if a.shape != (n,) or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("invalid kinematic measurement")
    return a.astype(float)


def _local(joints: np.ndarray):
    rotation = np.eye(3)
    p = np.zeros(3)
    rotations = Rotation.from_euler("z", joints[:, None]).as_matrix()
    for link, twist, joint in zip(_LINKS, _TWISTS, rotations, strict=True):
        p += rotation @ link
        rotation = rotation @ twist @ joint
    return p + rotation[:, 2] * (0.1065 + 0.097), rotation @ _HAND


def _attitude(value):
    q = _vector(value, 4)
    if abs(np.linalg.norm(q) - 1.0) > 1e-5:
        raise ValueError("quaternion must be unit length")
    return Rotation.from_quat(q).as_matrix()


@dataclass(frozen=True)
class Panda:
    origin: np.ndarray
    rotation: np.ndarray

    @classmethod
    def calibrate(cls, measurement: dict) -> Panda:
        q = _vector(measurement["robot0_joint_pos"], 7)
        if np.any(q < _MIN) or np.any(q > _MAX):
            raise ValueError("invalid starting posture")
        local, frame = _local(q)
        base = _attitude(measurement["robot0_eef_quat"]) @ frame.T
        origin = _vector(measurement["robot0_eef_pos"], 3) - base @ local
        return cls(origin, base)

    def fk(self, joints):
        point, frame = _local(_vector(joints, 7))
        return self.origin + self.rotation @ point, self.rotation @ frame

    def drift(self, observation: dict) -> tuple[float, float]:
        p, frame = self.fk(observation["robot0_joint_pos"])
        angle = Rotation.from_matrix(_attitude(observation["robot0_eef_quat"]) @ frame.T)
        error = _vector(observation["robot0_eef_pos"], 3) - p
        return float(np.linalg.norm(error)), float(angle.magnitude())

    def preview(self, measured: dict, position, quaternion_wxyz, *, margin=0.015) -> dict:
        """Solve from the measured posture, reporting residuals even on refusal."""
        start = _vector(measured["robot0_joint_pos"], 7)
        point = _vector(position, 3)
        orientation = _attitude(np.roll(_vector(quaternion_wxyz, 4), -1))
        if not 0.0 <= margin <= 0.15:
            raise ValueError("invalid joint margin")
        position_drift, angle_drift = self.drift(measured)
        if position_drift > 0.006 or angle_drift > 0.04 or np.any(start < _MIN) or np.any(start > _MAX):
            return {"status": "uncertain", "reason": "inconsistent_encoders", "collision_scope": "none"}

        def delta(q):
            pos, rot = self.fk(q)
            return np.r_[
                pos - point,
                0.16 * Rotation.from_matrix(orientation @ rot.T).as_rotvec(),
                0.0006 * (q - start),
            ]

        lo, hi = _MIN + margin, _MAX - margin
        result = least_squares(delta, np.clip(start, lo, hi), bounds=(lo, hi), max_nfev=96)
        q = result.x
        err = float(np.linalg.norm(result.fun[:3]))
        angle = float(np.linalg.norm(result.fun[3:6]) / 0.16)
        slack = float(np.minimum(q - _MIN, _MAX - q).min())
        ok = result.success and err <= 0.003 and angle <= 0.025 and slack >= margin - 1e-8
        return {
            "status": "success" if ok else "refused",
            "method": "panda_bounded_least_squares/v1",
            "iterations": int(result.nfev),
            "position_error_m": err,
            "angle_error_rad": angle,
            "min_margin_rad": slack,
            "collision_scope": "none",
            "joint_target": q.tolist() if ok else None,
        }
