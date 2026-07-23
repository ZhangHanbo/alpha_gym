"""Franka Panda + parallel gripper embodiment.

URDF: third_party/ManiSkill/mani_skill/assets/robots/panda/panda_v2.urdf
ManiSkill `robot_uids`: "panda" (or "panda_wristcam"). When using the
ManiSkill backend the URDF is resolved automatically via the registry, so
the urdf_path here is primarily for non-ManiSkill backends (PyBullet,
Isaac Lab) that load URDFs directly.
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
_PANDA_URDF = _REPO_ROOT / "third_party" / "ManiSkill" / "mani_skill" / "assets" / "robots" / "panda" / "panda_v2.urdf"


def franka_spec() -> EmbodimentSpec:
    return EmbodimentSpec(
        name="panda",
        urdf_path=str(_PANDA_URDF),
        base_link="panda_link0",
        ee_link="panda_hand_tcp",
        fingertip_links=("panda_leftfinger", "panda_rightfinger"),
        controller_layout=ControllerLayout(
            name="pd_ee_delta_pose",
            slices={"arm": (0, 6), "gripper": (6, 7)},
            action_dim=7,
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
        extras={
            "maniskill_robot_uids": "panda",
            "real_robot_driver": "franka_polymetis",  # placeholder for sim2real
        },
    )
