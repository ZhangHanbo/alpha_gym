"""Fetch mobile manipulator embodiment.

Fetch is a single-arm wheeled mobile manipulator with a torso lift, head
pan/tilt, and 7-DoF arm + parallel gripper. ManiSkill ships a Fetch
robot_uids ("fetch") and the legacy ``alpha_gym/envs/maniskill_env.py`` already
drives it via whole-body MPC. This spec exposes the same robot to the
new TaskSpec/SimBackend pipeline.

Action layout matches the legacy ``examples/teleop.py``:
    [torso, j1..j7, head_pan, head_tilt, base_lin, base_ang, gripper]
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from alpha_gym.simulations.base import (
    CameraSpec,
    ControllerLayout,
    EmbodimentSpec,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_FETCH_URDF = (
    _REPO_ROOT / "third_party" / "ManiSkill" / "mani_skill"
    / "assets" / "robots" / "fetch" / "fetch.urdf"
)


def fetch_spec() -> EmbodimentSpec:
    return EmbodimentSpec(
        name="fetch",
        urdf_path=str(_FETCH_URDF),
        base_link="base_link",
        ee_link="gripper_link",
        fingertip_links=("l_gripper_finger_link", "r_gripper_finger_link"),
        controller_layout=ControllerLayout(
            name="pd_joint_pos+base_vel",
            slices={
                "torso": (0, 1),
                "arm": (1, 8),
                "head": (8, 10),
                "base": (10, 12),
                "gripper": (12, 13),
            },
            action_dim=13,
        ),
        cameras=(
            CameraSpec(name="head_camera", width=320, height=240, fov=1.0,
                       parent_link="head_camera_link"),
            CameraSpec(name="base_camera", width=512, height=384, fov=1.2),
        ),
        initial_qpos=np.zeros(13, dtype=np.float32),
        extras={
            "maniskill_robot_uids": "fetch",
            "real_robot_driver": "fetch_robotics_ros",
        },
    )
