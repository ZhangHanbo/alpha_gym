"""LEAP Hand (multi-finger dexterous hand) embodiment.

URDF: third_party/LEAP_Hand_Sim/assets/leap_hand/robot.urdf
LEAP is the canonical low-cost research dexterous hand (RSS 2023, CMU).

Caveat: when this URDF is converted to USD for Isaac Lab, the URDF→USD
converter does not auto-generate collision filters between adjacent
fingertip links. Add a manual filter override before using in Isaac Lab.
ManiSkill (SAPIEN) loads the URDF directly without that issue.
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
_LEAP_URDF = _REPO_ROOT / "third_party" / "LEAP_Hand_Sim" / "assets" / "leap_hand" / "robot.urdf"


def leap_spec() -> EmbodimentSpec:
    fingertips = (
        "fingertip",         # index
        "fingertip_2",       # middle
        "fingertip_3",       # ring
        "thumb_fingertip",   # thumb
    )
    return EmbodimentSpec(
        name="leap",
        urdf_path=str(_LEAP_URDF),
        base_link="palm_lower",
        ee_link="palm_lower",
        fingertip_links=fingertips,
        controller_layout=ControllerLayout(
            name="pd_joint_pos",
            slices={"hand": (0, 16)},
            action_dim=16,
        ),
        cameras=(
            CameraSpec(name="external_camera", width=320, height=240, fov=1.0),
        ),
        initial_qpos=np.zeros(16, dtype=np.float32),
        extras={
            "maniskill_robot_uids": None,   # not in ManiSkill registry; use raw URDF loader
            "isaaclab_collision_filter_warning": True,
            "real_robot_driver": "leap_hand_sdk",  # see third_party/LEAP_Hand_Sim/leap_python.py
        },
    )
