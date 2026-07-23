"""Hello Robot Stretch-3 mobile manipulator embodiment.

Model: third_party/stretch_mujoco/stretch_mujoco/models/stretch.xml (MuJoCo)

Stretch ships only as MuJoCo XML in `stretch_mujoco`. For ManiSkill/SAPIEN
we need a URDF — fetch from `hello-robot/stretch_urdf` (separate repo) or
convert from MJCF. T-EMB-STRETCH treats this as a known gap: we expose the
spec but `urdf_path` may be empty until a URDF is present.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from alpha_gym.sim_adapters.base import (
    CameraSpec,
    ControllerLayout,
    EmbodimentSpec,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_STRETCH_MJCF = _REPO_ROOT / "third_party" / "stretch_mujoco" / "stretch_mujoco" / "models" / "stretch.xml"


def stretch_spec() -> EmbodimentSpec:
    return EmbodimentSpec(
        name="stretch",
        urdf_path=str(_STRETCH_MJCF),  # MJCF for now; URDF gap recorded in extras
        base_link="base_link",
        ee_link="link_grasp_center",
        fingertip_links=("link_gripper_finger_left", "link_gripper_finger_right"),
        controller_layout=ControllerLayout(
            name="pd_joint_pos+base_vel",
            slices={
                "arm": (0, 6),       # lift, arm extension, wrist yaw/pitch/roll
                "gripper": (6, 7),
                "head": (7, 9),      # pan, tilt
                "base": (9, 11),     # linear, angular vel
            },
            action_dim=11,
        ),
        cameras=(
            CameraSpec(name="head_camera", width=320, height=240, fov=1.0,
                       parent_link="link_head"),
            CameraSpec(name="navigation_camera", width=640, height=480, fov=1.4,
                       parent_link="link_head_pan"),
        ),
        initial_qpos=np.zeros(11, dtype=np.float32),
        extras={
            "maniskill_robot_uids": None,
            "model_format": "mjcf",
            "urdf_gap": (
                "Stretch URDF not present in third_party/stretch_mujoco. "
                "Pull from hello-robot/stretch_urdf if needed for ManiSkill or PyBullet."
            ),
            "real_robot_driver": "stretch_body",  # the official Hello Robot driver
        },
    )
