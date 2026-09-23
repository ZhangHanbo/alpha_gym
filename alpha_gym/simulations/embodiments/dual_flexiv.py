"""R1 rack with mirrored Flexiv Rizon 4 arms and UMI3 grippers."""

from __future__ import annotations

import numpy as np

from alpha_gym.simulations.base import CameraSpec, ControllerLayout, EmbodimentSpec
from alpha_gym.simulations.pybullet.flexiv import (
    ARM_JOINT_NAMES,
    GRIPPER_JOINT_NAMES,
    load_model_manifest,
    resolve_r1_dual_flexiv_asset_root,
)


def dual_flexiv_spec(*, asset_root: str | None = None) -> EmbodimentSpec:
    """Build the model spec using the frozen R1/UMI3 asset manifest."""

    root = resolve_r1_dual_flexiv_asset_root(asset_root)
    manifest = load_model_manifest(root)
    movable_names = (
        *ARM_JOINT_NAMES["left"],
        GRIPPER_JOINT_NAMES["left"],
        *ARM_JOINT_NAMES["right"],
        GRIPPER_JOINT_NAMES["right"],
    )
    initial_qpos = np.asarray(
        [manifest["pose_frames"]["720"][name] for name in movable_names],
        dtype=np.float32,
    )
    arm_limits = np.asarray(
        (
            (-2.8798, 2.8798),
            (-2.3562, 2.3562),
            (-3.0543, 3.0543),
            (-1.9548, 2.7751),
            (-3.0543, 3.0543),
            (-1.4835, 4.6251),
            (-3.0543, 3.0543),
        ),
        dtype=np.float32,
    )
    qpos_limits = np.vstack(
        (
            arm_limits,
            np.asarray(((0.0, 1.03319227879),), dtype=np.float32),
            arm_limits,
            np.asarray(((0.0, 1.03319227879),), dtype=np.float32),
        )
    )
    return EmbodimentSpec(
        name="dual_flexiv_umi3",
        urdf_path=str(root / "urdf/r1_dual_flexiv_umi3.urdf"),
        base_link="r1_rack",
        ee_link="right_flange",
        fingertip_links=(
            "right_gripper_base",
            "right_gripper_moving_finger",
            "left_gripper_base",
            "left_gripper_moving_finger",
        ),
        controller_layout=ControllerLayout(
            name="umi_relative_tcp_rot6d+gripper_norm",
            slices={
                "right_translation": (0, 3),
                "right_rotation_6d": (3, 9),
                "right_gripper": (9, 10),
                "left_translation": (10, 13),
                "left_rotation_6d": (13, 19),
                "left_gripper": (19, 20),
            },
            action_dim=20,
        ),
        cameras=(
            CameraSpec(
                name="right_wrist_0_rgb",
                width=288,
                height=384,
                fov=np.deg2rad(145.0),
                parent_link="right_gripper_base",
            ),
            CameraSpec(
                name="left_wrist_0_rgb",
                width=288,
                height=384,
                fov=np.deg2rad(145.0),
                parent_link="left_gripper_base",
            ),
            CameraSpec(name="base_0_rgb", width=224, height=224, fov=np.deg2rad(62.0)),
        ),
        initial_qpos=initial_qpos,
        qpos_limits=qpos_limits,
        extras={
            "backend": "pybullet",
            "combined_body": True,
            "movable_joint_order": movable_names,
            "policy_arm_order": ("right", "left"),
            "tcp_offset_from_flange_m": (0.0, 0.0, 0.17),
            "gripper_width_calibration_m": (0.0, 0.12179345926497333),
            "wrist_camera_pose_source": "cad_lens_geometry_v1",
            "wrist_camera_calibration": "approximate_not_factory_calibrated",
            "arm_surface_texture": "generated_powder_coat_v1",
            "dynamics_validated": False,
            "source_manifest": str(root / "manifest.json"),
            "asset_variant": manifest.get("asset_variant", "source_cad"),
        },
    )


__all__ = ["dual_flexiv_spec"]
