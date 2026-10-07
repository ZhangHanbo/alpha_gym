"""Two Panda arms driven by the dual-Franka world-frame delta action contract."""

from __future__ import annotations

import numpy as np

from alpha_gym.simulations.base import (
    CameraSpec,
    ControllerLayout,
    EmbodimentSpec,
)

_PANDA_URDF = "pybullet_data://franka_panda/panda.urdf"


def dual_franka_spec() -> EmbodimentSpec:
    return EmbodimentSpec(
        name="dual_franka",
        urdf_path=str(_PANDA_URDF),  # backend instantiates twice with offsets
        base_link="dual_base",
        ee_link="left_panda_hand_tcp",
        fingertip_links=(
            "left_panda_leftfinger",
            "left_panda_rightfinger",
            "right_panda_leftfinger",
            "right_panda_rightfinger",
        ),
        controller_layout=ControllerLayout(
            name="dual_franka_world_delta_rotvec_width_m_v1",
            slices={
                "left_arm": (0, 6),
                "left_gripper": (6, 7),
                "right_arm": (7, 13),
                "right_gripper": (13, 14),
            },
            action_dim=14,
        ),
        cameras=(
            CameraSpec(
                name="left_hand_camera", width=320, height=240, fov=1.0, parent_link="left_panda_hand"
            ),
            CameraSpec(
                name="right_hand_camera", width=320, height=240, fov=1.0, parent_link="right_panda_hand"
            ),
            CameraSpec(name="overhead_camera", width=640, height=480, fov=1.2),
        ),
        # 9 qpos per arm (7 joints + 2 fingers) × 2 arms. Note qpos dim (18)
        # intentionally differs from action_dim (14): the ee-delta-pose
        # controller consumes 6 pose deltas + 1 gripper per arm.
        initial_qpos=np.zeros(18, dtype=np.float32),
        extras={
            "backend": "pybullet",
            "policy_arm_order": ("left", "right"),
            "action_frame": "world",
            "gripper_unit": "m",
        },
    )
