"""TriFinger embodiment (Real Robot Challenge).

3 finger × 3-DoF (9-DoF total) tabletop dexterous platform from MPI/ETH.
Used in the Real Robot Challenge 2020/2021/2022 benchmark suite.

The ManiSkill backend loads this robot via the registry uid
``trifingerpro`` (assets ship with mani_skill). ``urdf_path`` remains a
placeholder for URDF-loading backends (PyBullet) until
``trifinger_simulation`` is vendored under ``third_party/`` (M8).
"""

from __future__ import annotations

import numpy as np

from alpha_gym.simulations.base import (
    CameraSpec,
    ControllerLayout,
    EmbodimentSpec,
)


def trifinger_spec() -> EmbodimentSpec:
    return EmbodimentSpec(
        name="trifinger",
        urdf_path="<missing:trifinger_simulation>",  # set when submodule is added
        base_link="base",
        ee_link="finger_tip_0",
        fingertip_links=("finger_tip_0", "finger_tip_120", "finger_tip_240"),
        controller_layout=ControllerLayout(
            name="pd_joint_pos",
            slices={"fingers": (0, 9)},
            action_dim=9,
        ),
        cameras=(
            CameraSpec(name="camera_60", width=270, height=270, fov=1.0),
            CameraSpec(name="camera_180", width=270, height=270, fov=1.0),
            CameraSpec(name="camera_300", width=270, height=270, fov=1.0),
        ),
        initial_qpos=np.zeros(9, dtype=np.float32),
        extras={
            "maniskill_robot_uids": "trifingerpro",
            # mani_skill's trifinger URDF uses stl meshes -> PyBullet-loadable.
            "urdf_variants": {
                "pybullet": "maniskill_asset://robots/trifinger/trifingerpro.urdf",
            },
            "real_robot_driver": "trifinger_user_software",
            "submodule_required": "trifinger_simulation",  # for URDF-loading backends only
        },
    )
