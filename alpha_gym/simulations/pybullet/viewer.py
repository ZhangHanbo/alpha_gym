"""An independent, movable overhead view for the PyBullet playgrounds."""

from __future__ import annotations

from collections.abc import Callable
from math import atan, degrees, radians, tan

import numpy as np

from alpha_gym.simulations.runtime_v2 import CameraFrame

_WIDTH, _HEIGHT = 640, 480
_ASPECT = _WIDTH / _HEIGHT
_CAMERA_HEIGHT_M = 1.8


def render_overhead(
    render_raw: Callable[..., tuple],
    *,
    table_center: tuple[float, float, float],
    table_half_extents: tuple[float, float, float],
    pan_x: float,
    pan_y: float,
    zoom: float,
    physics_step: int,
    control_step: int,
) -> CameraFrame:
    """Frame the work surface and render from a translated vertical viewpoint."""
    half_x, half_y, half_z = table_half_extents
    center_x, center_y, center_z = table_center
    half_height = 1.25 * max(half_y, half_x / _ASPECT)
    target = np.array(
        (center_x + pan_x * half_height * _ASPECT, center_y + pan_y * half_height, center_z + half_z)
    )
    eye = target + (0.0, 0.0, _CAMERA_HEIGHT_M)
    fov = degrees(2 * atan(half_height / (_CAMERA_HEIGHT_M * zoom)))
    rgb, *_, view = render_raw(
        width=_WIDTH,
        height=_HEIGHT,
        eye=eye,
        target=target,
        up=np.array((0.0, 1.0, 0.0)),
        near=0.05,
        far=8.0,
        fov_deg=fov,
    )
    focal = 0.5 * _HEIGHT / tan(radians(fov) / 2)
    intrinsics = np.array(((focal, 0.0, (_WIDTH - 1) / 2), (0.0, focal, (_HEIGHT - 1) / 2), (0.0, 0.0, 1.0)))
    return CameraFrame(
        name="task_topdown",
        rgb=rgb,
        depth_m=None,
        intrinsics=intrinsics,
        extrinsics_world_from_camera=np.linalg.inv(np.asarray(view).reshape(4, 4, order="F")),
        physics_step=physics_step,
        control_step=control_step,
    )
