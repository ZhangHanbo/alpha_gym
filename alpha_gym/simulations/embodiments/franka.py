"""Panda arm component for dual-Franka scenes; assets ship with PyBullet."""

from __future__ import annotations

import numpy as np

from alpha_gym.simulations.base import (
    CameraSpec,
    ControllerLayout,
    EmbodimentSpec,
)

_PANDA_URDF = "pybullet_data://franka_panda/panda.urdf"


def franka_spec() -> EmbodimentSpec:
    return EmbodimentSpec(
        name="panda",
        urdf_path=str(_PANDA_URDF),
        base_link="panda_link0",
        ee_link="panda_grasptarget",
        fingertip_links=("panda_leftfinger", "panda_rightfinger"),
        # pd_joint_pos: raw joint-position targets (7 arm + 1 gripper) — the
        # component joint layout; dual-arm policies use the runtime action contract.
        controller_layout=ControllerLayout(
            name="pd_joint_pos",
            slices={"arm": (0, 7), "gripper": (7, 8)},
            action_dim=8,
        ),
        cameras=(
            CameraSpec(name="hand_camera", width=320, height=240, fov=1.0,
                       parent_link="panda_hand"),
            CameraSpec(name="base_camera", width=512, height=384, fov=1.2),
        ),
        initial_qpos=np.array(
            [0.0, np.pi / 8, 0.0, -np.pi * 5 / 8, 0.0, np.pi * 3 / 4, np.pi / 4, 0.04, 0.04],
            dtype=np.float32,
        ),
        # Official Panda joint limits (7 arm joints) + finger travel (2 × [0, 0.04] m).
        qpos_limits=np.array(
            [
                [-2.8973, 2.8973],
                [-1.7628, 1.7628],
                [-2.8973, 2.8973],
                [-3.0718, -0.0698],
                [-2.8973, 2.8973],
                [-0.0175, 3.7525],
                [-2.8973, 2.8973],
                [0.0, 0.04],
                [0.0, 0.04],
            ],
            dtype=np.float32,
        ),
        extras={"backend": "pybullet", "component_only": True},
    )
