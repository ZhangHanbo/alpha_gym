"""Dual-Franka bimanual embodiment.

Two Franka Panda arms mounted on a shared torso. Models bimanual
manipulation (ALOHA-class) without the ALOHA-specific hardware. Action
layout interleaves left + right arms.

Smoke-only: ManiSkill does not ship a built-in dual-Franka robot_uids;
``maniskill_robot_uids`` is None and the backend will need a custom
TaskSpec that loads two Franka URDFs side-by-side. Tasks tagged
``bimanual="bimanual"`` use this embodiment.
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
_PANDA_URDF = (_REPO_ROOT / "third_party" / "ManiSkill" / "mani_skill"
               / "assets" / "robots" / "panda" / "panda_v2.urdf")


def dual_franka_spec() -> EmbodimentSpec:
    return EmbodimentSpec(
        name="dual_franka",
        urdf_path=str(_PANDA_URDF),  # backend instantiates twice with offsets
        base_link="dual_base",
        ee_link="left_panda_hand_tcp",
        fingertip_links=(
            "left_panda_leftfinger", "left_panda_rightfinger",
            "right_panda_leftfinger", "right_panda_rightfinger",
        ),
        controller_layout=ControllerLayout(
            name="pd_ee_delta_pose+gripper",
            slices={
                "left_arm": (0, 6),     "left_gripper": (6, 7),
                "right_arm": (7, 13),   "right_gripper": (13, 14),
            },
            action_dim=14,
        ),
        cameras=(
            CameraSpec(name="left_hand_camera", width=320, height=240, fov=1.0,
                       parent_link="left_panda_hand"),
            CameraSpec(name="right_hand_camera", width=320, height=240, fov=1.0,
                       parent_link="right_panda_hand"),
            CameraSpec(name="overhead_camera", width=640, height=480, fov=1.2),
        ),
        # 9 qpos per arm (7 joints + 2 fingers) × 2 arms. Note qpos dim (18)
        # intentionally differs from action_dim (14): the ee-delta-pose
        # controller consumes 6 pose deltas + 1 gripper per arm.
        initial_qpos=np.zeros(18, dtype=np.float32),
        extras={
            "maniskill_robot_uids": None,
            "real_robot_driver": "dual_franka_polymetis",
            "left_offset_xy": (0.0, +0.30),
            "right_offset_xy": (0.0, -0.30),
        },
    )
