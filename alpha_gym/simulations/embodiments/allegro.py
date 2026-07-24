"""Allegro hand (Wonik Robotics) embodiment.

The Allegro 4-finger 16-DoF hand is the most-studied dexterous research
hand (DeXtreme, DexPoint). ManiSkill ships an Allegro URDF inside its
asset tree; we point at it. For non-ManiSkill backends, drop the same
URDF under ``third_party/`` (deferred — record gap in extras).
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
# ManiSkill ships allegro_hand under its assets tree:
_ALLEGRO_URDF = (
    _REPO_ROOT / "third_party" / "ManiSkill" / "mani_skill"
    / "assets" / "robots" / "allegro_hand" / "allegro_hand_right_glb.urdf"
)


def allegro_spec() -> EmbodimentSpec:
    fingertips = (
        "link_3.0_tip",   # index
        "link_7.0_tip",   # middle
        "link_11.0_tip",  # ring
        "link_15.0_tip",  # thumb
    )
    return EmbodimentSpec(
        name="allegro",
        urdf_path=str(_ALLEGRO_URDF),
        base_link="palm",
        ee_link="palm",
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
            "maniskill_robot_uids": "allegro_hand_right",
            # mani_skill's allegro URDF uses obj meshes -> PyBullet-loadable.
            "urdf_variants": {
                "pybullet": "maniskill_asset://robots/allegro/allegro_hand_right.urdf",
            },
            "real_robot_driver": "allegro_hand_sdk",
        },
    )
