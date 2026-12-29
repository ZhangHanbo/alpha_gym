"""Collision-checked Panda rim grasps for a single bowl placed on a plate."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class Pinch:
    yaw: float
    inset: float = 0.003
    height: float = -0.005
    pitch: float = 0.0
    detour: float = 0.0
    extraction: Literal["outward", "around_lip"] | None = None


def samples():
    # Sweep the near half of the rim, then adjust the height to clear
    # the support. A palm tilted away from a drawer can reach its inside.
    yield Pinch(-1.36, height=0.004, pitch=0.18)
    for route in ("outward", "around_lip"):
        yield Pinch(-1.36, height=0.004, pitch=0.18, extraction=route)
    angles = (-pi / 2, 0.0, -1.25, -1.0, 0.4, 1.0, pi / 2, pi)
    for inset in (0.003, 0.0):
        for yaw in angles:
            yield Pinch(yaw, inset)
    for yaw in (-11 * pi / 21, -3 * pi / 7, -pi / 3, 0.0, -0.5, 0.5, pi / 2):
        yield Pinch(yaw, height=0.0)
    # A protruding shelf can cut through the straight carry even when
    # both the pickup and placement are reachable. Try either side.
    for shift in (0.065, -0.065):
        for yaw in (-1.25, -pi / 2, 0.0):
            yield Pinch(yaw, detour=shift)


def _transfer(pick, release, detour):
    """Keep an OSC endpoint at each checked bend, within 220 control ticks."""
    high = max(pick[2] + 0.101, release[2] + 0.116)
    lift, approach = np.r_[pick[:2], high], np.r_[release[:2], high]
    if not detour:
        return (lift, approach, release), [52, 19, 25, 12, 32, 39, 25, 12]
    bend = 0.48 * lift + 0.52 * approach + [0, detour, 0]
    return (lift, bend, approach, release), [45, 18, 23, 12, 30, 23, 25, 25, 12]


def _extract(pick, target, route):
    """Move out of the tray while lifting, then clear the projecting handle."""
    # A tilted grasp tends to pull the rim along +X. Sample the near half of
    # the plate and leave space for the fingers on the drawer side (-Y).
    high = pick[2] + 0.101
    lift = np.r_[pick[:2], high] + [0, 0.018, 0]
    if route == "outward":
        release = target + [-0.024, 0.020, 0.034]
        return (lift, np.r_[release[:2], high], release), [52, 19, 25, 12, 32, 39, 25, 12]
    if route != "around_lip":
        raise ValueError("Unknown extraction path")
    release = target + [-0.024, 0.016, 0.034]
    lower = release + [0, 0.040, 0.079]
    path = (lift, np.r_[lower[:2], high], lower, release)
    return path, [47, 18, 23, 12, 29, 29, 29, 18, 12]


def rim_offset(centers, orientation, radial, pinch):
    """Estimate the ring in bowl coordinates, including when a bowl rests at an angle."""
    local = centers @ orientation
    top = local[local[:, 2] > local[:, 2].max() - 0.004]
    radius = np.median(np.linalg.norm(top[:, :2], axis=1))
    ray = orientation.T @ radial
    ray[2] = 0
    length = np.linalg.norm(ray)
    if len(top) < 4 or not 0.025 < radius < 0.10 or length < 0.8:
        return None
    return orientation @ ((radius - pinch.inset) * (ray / length) + [0, 0, top[:, 2].mean() + pinch.height])


def place(arm, binding, pinch):
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    m, d = arm.model, arm.data
    body = m.body(binding.bowl).id
    bowl = d.xpos[body].copy()
    plate = d.xpos[m.body(binding.plate).id].copy()
    if pinch.extraction and (bowl[2] - plate[2] < 0.10 or plate[1] - bowl[1] < 0.10):
        return None
    geoms = np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))
    if not len(geoms):
        return None
    radial = np.array([np.sin(pinch.yaw), np.cos(pinch.yaw), 0.0])
    offset = rim_offset(d.geom_xpos[geoms] - bowl, d.xmat[body].reshape(3, 3), radial, pinch)
    if offset is None:
        return None
    down = np.array([0.0, 0.0, -1.0])
    orientation = np.column_stack((radial, np.cross(down, radial), down))
    if pinch.pitch:
        orientation = Rotation.from_euler("y", pinch.pitch).as_matrix() @ orientation
    pick = bowl + offset
    joint = m.jnt_qposadr[m.body_jntadr[body]]

    def attach(qpos, point):
        qpos[joint : joint + 3] = point - offset

    for point in (pick + [0, 0, 0.117], pick + [0, 0, 0.044], pick):
        if not arm.travel(point, orientation, body):
            return None
    if not arm.pinch(pick, orientation, body, half_width=0.0012):
        return None
    if pinch.extraction:
        transfer, steps = _extract(pick, plate + offset, pinch.extraction)
    else:
        transfer, steps = _transfer(pick, plate + offset + [0, 0, 0.029], pinch.detour)
    release = transfer[-1]
    for point in transfer:
        if not arm.travel(point, orientation, body, half_width=0.0012, attachment=attach):
            return None
    if not arm.travel(release, orientation, body):
        return None
    return dict(
        object=binding.bowl,
        operator="carry",
        relation="on",
        source=bowl.tolist(),
        target=plate.tolist(),
        grasp_offset_m=offset.tolist(),
        yaw_rad=pinch.yaw,
        pitch_rad=pinch.pitch,
        release=release.tolist(),
        servo_waypoints=arm.endpoints,
        servo_steps=steps,
    )
