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

from alpha_gym.simulations.base import (
    CameraSpec,
    ControllerLayout,
    EmbodimentSpec,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PANDA_URDF = (_REPO_ROOT / "third_party" / "ManiSkill" / "mani_skill"
               / "assets" / "robots" / "panda" / "panda_v2.urdf")


def franka_spec() -> EmbodimentSpec:
    return EmbodimentSpec(
        name="panda",
        urdf_path=str(_PANDA_URDF),
        base_link="panda_link0",
        ee_link="panda_hand_tcp",
        fingertip_links=("panda_leftfinger", "panda_rightfinger"),
        # pd_joint_pos: raw joint-position targets (7 arm + 1 gripper) — the
        # action space shared by the planning executor, expert demos, BC
        # training, and eval (one representation end to end).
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
        extras={
            "maniskill_robot_uids": "panda",
            "real_robot_driver": "franka_polymetis",  # placeholder for sim2real
            # PyBullet cannot load ManiSkill's .glb-mesh URDF — use the
            # obj-mesh variant that ships with pybullet_data.
            "urdf_variants": {"pybullet": "pybullet_data://franka_panda/panda.urdf"},
            # SRDF beside the ManiSkill URDF (mplib planning; see planning/).
            "srdf_path": str(_PANDA_URDF).replace(".urdf", ".srdf"),
        },
    )
