"""Stock R1Pro kinematics in the robot base frame, using only joint measurements.

Dimensions and axes are from the 2026 robot asset r1pro_with_meta_links.urdf.
The published hand position is 60 mm below the gripper link. We compare it
with the chain at run time before trusting an inverse solution. The closed
finger tips extend approximately 18 mm beyond that position.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

_JOINT_AXES = np.eye(3)[[1, 1, 1, 2, 1, 0, 2, 1, 2, 1, 0]]
_JOINT_AXES[2] *= -1.0
_TRUNK = (
    (-0.079032, 0, 0.34265),
    (0, 0, 0.4),
    (0, 0.0001005, 0.3),
    (0, -0.00010015, 0.09962),
)
_TOOL = np.array([-0.0295, 0.0, -0.22065])


def head_camera(trunk):
    """Stock 2026 ZED optical frame in the current base, from the four trunk encoders.

    The camera prim's half turn about X cancels the USD to pinhole convention
    change. The optical centre is offset from the zed_joint at the stereo rig.
    """
    angles = np.asarray(trunk, dtype=float)
    if angles.shape != (4,) or not np.isfinite(angles).all():
        raise ValueError("invalid_trunk_angles")
    origin, axes = np.zeros(3), np.eye(3)
    rotations = Rotation.from_rotvec(_JOINT_AXES[:4] * angles[:, None]).as_matrix()
    for shift, joint in zip(_TRUNK, rotations, strict=True):
        origin += axes @ shift
        axes = axes @ joint
    origin += axes @ [0.065511, 0.060003, 0.47598]
    axes = axes @ Rotation.from_euler("xyz", [-1.9199, 0, -1.5708]).as_matrix()
    return origin + axes @ [0.060, 0.0, 0.010], axes


def _links(side):
    if side not in {"left", "right"}:
        raise ValueError("Unknown R1Pro arm")
    x, y, z = (0.025012, 0.035065, 0.028) if side == "left" else (0.023988, 0.035058, -0.028001)
    s = 1 if side == "left" else -1
    return np.array(
        [
            *_TRUNK,
            (-0.00048618 if s > 0 else -0.00048706, s * (0.170734 if s > 0 else 0.170736), 0.30302),
            (x, s * 0.081265, 0),
            (-x, 0, -0.1155),
            (0, y, -0.1945),
            (0, -y, -0.095),
            (0, -z, -0.16305),
            (0.0295, z, 0),
        ]
    )


def limits(arm):
    if arm not in ("left", "right"):
        raise ValueError("Unknown R1Pro arm")
    return (
        np.array(
            [-4.4505, -0.1744 if arm == "left" else -3.1415, -2.3561, -2.0943, -2.3561, -1.0471, -1.5707]
        ),
        np.array([1.3089, 3.1415 if arm == "left" else 0.1744, 2.3561, 0.3490, 2.3561, 1.0471, 1.5707]),
    )


def _chain(trunk, q, links):
    values = np.concatenate((trunk, q))
    if values.shape != (11,) or not np.isfinite(values).all():
        raise ValueError("Invalid R1Pro joint measurement")
    rotations = Rotation.from_rotvec(_JOINT_AXES * values[:, None]).as_matrix()
    frame = np.eye(3)
    axes = np.empty((7, 3))
    locations = np.empty((7, 3))
    p = np.zeros(3)
    for i, (joint, shift) in enumerate(zip(rotations, links, strict=True)):
        p += frame @ shift
        if i >= 4:
            locations[i - 4] = p
            axes[i - 4] = frame @ _JOINT_AXES[i]
        frame = frame @ joint
    return p + frame @ _TOOL, -frame[:, 2], locations, axes


def forward(trunk, q, arm):
    """Hand centre and closed finger axis in the measurement frame."""
    return _chain(trunk, q, _links(arm))[:2]


def solve(trunk, q, arm, position, *, direction=None, tip=False):
    """Bounded local IK. An unreachable direction or position returns no solution."""
    target = np.asarray(position, float)
    start = np.asarray(q, float)
    if target.shape != (3,) or not np.isfinite(target).all() or start.shape != (7,):
        raise ValueError("Invalid Cartesian or joint target")
    desired = None
    if direction is not None:
        desired = np.asarray(direction, float)
        if desired.shape != (3,) or not np.isfinite(desired).all() or abs(np.linalg.norm(desired) - 1) > 0.01:
            raise ValueError("Expected a press direction of unit length")
    low, high = limits(arm)
    links = _links(arm)
    for seed in (start, np.array([-0.36, 0.48 if arm == "left" else -0.48, 0, -1.25, 0, -0.40, 0])):
        joints = np.clip(seed, low, high)
        stale = 0
        best = np.inf
        for _ in range(65):
            p, axis, locations, axes = _chain(trunk, joints, links)
            if tip:
                p += 0.018 * axis
            delta = target - p
            if np.linalg.norm(delta) < 0.003 and (desired is None or desired @ axis > 0.91):
                return joints
            j = np.cross(axes, p - locations).T
            if desired is not None:
                j = np.vstack([j, 0.11 * np.cross(axes, axis).T])
                delta = np.r_[delta, 0.11 * (desired - axis)]
            cost = float(np.linalg.norm(delta))
            if cost < best - 0.00005:
                best, stale = cost, 0
            stale += 1
            if stale > 11:
                break
            # Remove saturated columns instead of integrating beyond joint limits.
            for _ in range(3):
                dq = j.T @ np.linalg.solve(j @ j.T + np.eye(len(delta)) * 0.023**2, delta)
                frozen = ((joints <= low + 1e-5) & (dq < 0)) | ((joints >= high - 1e-5) & (dq > 0))
                if not np.any(frozen):
                    break
                j[:, frozen] = 0
            joints = np.clip(joints + dq * min(1.0, 0.17 / max(float(np.max(abs(dq))), 1e-6)), low, high)
    return None
