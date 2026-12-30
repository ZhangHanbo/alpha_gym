"""Bounded, time-discretized controller references independent of physics.

Each row is a reference at the end of one control interval. These are not a
robot-specific action codec. IK, feedback, collision checks and state/force
limits remain the responsibility of the qualified execution adapter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def _vector(value, n=None):
    data = np.asarray(value, dtype=float)
    if data.ndim != 1 or not data.size or (n and data.size != n) or not np.isfinite(data).all():
        raise ValueError("Invalid path parameter")
    return data


def _fractions(steps):
    if type(steps) is not int or not 1 <= steps <= 20000:
        raise ValueError("Invalid path duration")
    return np.arange(1, steps + 1) / steps


def _positive(value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Expected positive finite rate")
    return value


def joint_path(start, goal, *, steps, dt, speed, limits):
    """Joint positions in rad or m. Torso and non-arm joints use the same law."""
    initial = _vector(start)
    target = _vector(goal, len(initial))
    rates = _vector(speed, len(initial))
    bounds = np.asarray(limits, dtype=float)
    phase = _fractions(steps)
    if bounds.shape != (len(initial), 2) or not np.isfinite(bounds).all():
        raise ValueError("Missing joint limits")
    if (np.minimum(initial, target) < bounds[:, 0]).any() or (
        np.maximum(initial, target) > bounds[:, 1]
    ).any():
        raise ValueError("Joint limit exceeded")
    if (rates <= 0).any() or (np.abs(target - initial) > rates * steps * _positive(dt) + 1e-12).any():
        raise ValueError("Joint rate exceeded")
    return initial + phase[:, None] * (target - initial)


def gripper(start_m, goal_m, *, steps, dt, speed_m_s, width_bounds_m, force_limit_n=None, maximum_n=None):
    """Aperture and optional actuator limit. No force measurements are assumed."""
    path = joint_path([start_m], [goal_m], steps=steps, dt=dt, speed=[speed_m_s], limits=[width_bounds_m])
    if force_limit_n is None:
        return path
    if maximum_n is None or not 0 <= force_limit_n <= _positive(maximum_n):
        raise ValueError("Unavailable or excessive force command")
    return np.column_stack([path, np.full(steps, force_limit_n)])


def base_path(delta, *, steps, dt, speed_m_s, yaw_rate_rad_s):
    """Planar displacement (m, m, rad) expressed in the initial base frame."""
    offset = _vector(delta, 3)
    phase = _fractions(steps)
    duration = steps * _positive(dt)
    if np.linalg.norm(offset[:2]) > duration * _positive(speed_m_s) or abs(offset[2]) > duration * _positive(
        yaw_rate_rad_s
    ):
        raise ValueError("Base rate exceeded")
    return phase[:, None] * offset


def pose_path(
    start,
    *,
    steps,
    dt,
    translation=(0, 0, 0),
    rotation=(0, 0, 0),
    pivot=None,
    speed_m_s=0.25,
    angular_rate_rad_s=1.5,
):
    """XYZ + wxyz poses from a straight line, axis-angle arc or helix.

    The pivot and the total rotation vector are in the same frame as start.
    Axial translation plus rotation produces a screw motion without wrapping
    angles, including rotations beyond one revolution. Zero deltas hold.
    """
    from .pybullet.action import quat_multiply_wxyz, rotvec_to_quat_wxyz

    pose = _vector(start, 7)
    if not np.isclose(np.linalg.norm(pose[3:]), 1, rtol=0, atol=1e-6):
        raise ValueError("Invalid start quaternion")
    delta, axis = _vector(translation, 3), _vector(rotation, 3)
    center = pose[:3] if pivot is None else _vector(pivot, 3)
    offset = pose[:3] - center
    phase = _fractions(steps)
    duration = steps * _positive(dt)
    # Triangle inequality bounds tangential speed even on a long arc.
    if np.linalg.norm(delta) + np.linalg.norm(np.cross(axis, offset)) > _positive(speed_m_s) * duration:
        raise ValueError("TCP rate exceeded")
    angle = np.linalg.norm(axis)
    if angle > _positive(angular_rate_rad_s) * duration:
        raise ValueError("Angular rate exceeded")
    xyz = pose[:3] + phase[:, None] * delta
    if angle:
        unit = axis / angle
        theta = phase[:, None] * angle
        xyz += np.sin(theta) * np.cross(unit, offset)
        xyz += (1 - np.cos(theta)) * np.cross(unit, np.cross(unit, offset))
    q = [quat_multiply_wxyz(rotvec_to_quat_wxyz(axis * t), pose[3:]) for t in phase]
    return np.column_stack([xyz, q])


def synchronized(**paths):
    """Validate the complete batch before yielding. Shorter channels hold their final reference."""
    channels = {k: np.asarray(v, dtype=float) for k, v in paths.items()}
    if not channels or any(v.ndim != 2 or not v.size or not np.isfinite(v).all() for v in channels.values()):
        raise ValueError("Invalid synchronized controller batch")
    for i in range(max(map(len, channels.values()))):
        yield {name: v[min(i, len(v) - 1)].copy() for name, v in channels.items()}


@dataclass(frozen=True)
class SkillRequirement:
    channels: tuple[str, ...]
    expression: str
    arms: int = 1
    fixture: str | None = None

    def require_hardware(self, robot, *, views=(), depth=False, verified_ik=False):
        """Filter candidate skills, without authorizing execution or publication.

        A joint-controlled arm may accept a pose path only through a separately
        checked IK adapter. Its realized control remains a joint path.
        """
        channels = set(self.channels)
        if verified_ik and "pose_path" in channels and "pose_path" not in {c.name for c in robot.controllers}:
            channels.remove("pose_path")
            channels.add("joint_path")
        robot.require(*channels, arms=self.arms, views=views, depth=depth)


# A declared expression never authorizes a tool on a robot. Unknown or
# experimental skills remain unavailable until the scoped release gate passes.
SKILLS = {
    "pick_place": SkillRequirement(("pose_path", "gripper"), "approach, close, transport, release"),
    "push": SkillRequirement(("pose_path",), "approach, line, retreat"),
    "pull": SkillRequirement(("pose_path", "gripper"), "close, line, release"),
    "open": SkillRequirement(("pose_path", "gripper"), "grasp handle, line or arc, release"),
    "close": SkillRequirement(("pose_path",), "bounded push along slide or hinge"),
    "press": SkillRequirement(("pose_path",), "bounded line, dwell, retract", fixture="button"),
    "turn": SkillRequirement(("pose_path", "gripper"), "grasp, rotate, release", fixture="knob"),
    "screw": SkillRequirement(("pose_path", "gripper"), "grasp, helix, release, regrasp"),
    "wipe": SkillRequirement(("pose_path",), "bounded approach, alternating strokes", fixture="surface"),
    "hammer": SkillRequirement(("pose_path", "gripper"), "grasp, lift, bounded swing, retract"),
    "flip": SkillRequirement(("pose_path", "gripper"), "support, lift, arc, release"),
    "cut": SkillRequirement(("pose_path", "gripper"), "grasp tool, repeated forward/down strokes"),
    "fold": SkillRequirement(("pose_path", "gripper"), "grasp corners, synchronized arcs, release", 2),
    "bimanual": SkillRequirement(("joint_path",), "synchronized mirrored movement", 2, "dual"),
    "navigate": SkillRequirement(("base_path",), "bounded planar waypoints", 0),
}
