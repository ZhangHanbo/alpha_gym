"""Sim-to-real calibration loaders.

Read intrinsics + extrinsics from a real-robot YAML and apply them to the
sim's camera spec. The YAML schema is intentionally minimal so a calibration
captured by ROS / Polymetis / Hello-Robot tools can be dropped in directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import yaml


@dataclass
class CameraCalibration:
    name: str
    intrinsics: np.ndarray          # 3x3
    extrinsics: np.ndarray          # 4x4 in robot/base frame
    distortion: Optional[np.ndarray] = None
    image_width: int = 640
    image_height: int = 480


def load_camera_yaml(path: str | Path) -> CameraCalibration:
    """Load a calibration YAML produced by camera_calibration / kalibr / etc.

    Expected schema:
        name: head_camera
        image_width: 640
        image_height: 480
        intrinsics: [fx, 0, cx, 0, fy, cy, 0, 0, 1]
        extrinsics_4x4: [[...], [...], [...], [...]]
        distortion: [k1, k2, p1, p2, k3]   # optional
    """
    data = yaml.safe_load(Path(path).read_text())
    intrinsics = np.asarray(data["intrinsics"], dtype=np.float64).reshape(3, 3)
    extrinsics = np.asarray(data["extrinsics_4x4"], dtype=np.float64).reshape(4, 4)
    distortion = (
        np.asarray(data["distortion"], dtype=np.float64) if "distortion" in data else None
    )
    return CameraCalibration(
        name=data.get("name", Path(path).stem),
        intrinsics=intrinsics,
        extrinsics=extrinsics,
        distortion=distortion,
        image_width=int(data.get("image_width", 640)),
        image_height=int(data.get("image_height", 480)),
    )


def fov_from_intrinsics(intrinsics: np.ndarray, image_height: int) -> float:
    """Vertical FOV in radians, matching the convention used by `CameraSpec.fov`."""
    fy = intrinsics[1, 1]
    return float(2 * np.arctan2(image_height / 2, fy))


def camera_spec_from_calibration(
    calib: CameraCalibration,
    *,
    parent_link: Optional[str] = None,
):
    """Convert a real-camera calibration into a sim `CameraSpec`.

    The extrinsics 4x4 becomes the camera pose (robot/base frame), the
    vertical FOV is derived from the intrinsics, and width/height carry
    over — so a sim camera can be mounted to match the real rig.
    """
    from alpha_gym.simulations.base import CameraSpec

    return CameraSpec(
        name=calib.name,
        width=calib.image_width,
        height=calib.image_height,
        fov=fov_from_intrinsics(calib.intrinsics, calib.image_height),
        pose=calib.extrinsics.copy(),
        parent_link=parent_link,
    )
