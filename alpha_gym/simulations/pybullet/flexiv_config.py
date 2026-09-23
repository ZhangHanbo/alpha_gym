"""Configuration for the R1 dual-Flexiv/UMI3 PyBullet runtime."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from alpha_gym.simulations.pybullet.config import PhysicsConfig

# The physical-width calibration packaged with the Hive UMI recordings.  The
# URDF itself only exposes a hinge angle, so keeping this calibration explicit
# is what makes the policy's normalized gripper value reversible.
UMI3_MAX_WIDTH_M = 0.12179345926497333

# Optical poses recovered from the camera-lens sub-meshes in the delivered
# left/right UMI3 CAD.  They place the virtual pinhole just outside the lens
# surface instead of inside the gripper body.  The source package has no
# factory intrinsics/extrinsics, so these remain CAD-derived approximations.
RIGHT_WRIST_CAMERA_EYE_LOCAL_M = (-0.0759618, 0.0620380, 0.0740604)
LEFT_WRIST_CAMERA_EYE_LOCAL_M = (-0.0759618, -0.0620380, 0.0740604)
RIGHT_WRIST_CAMERA_FORWARD_LOCAL = (0.5053070, -0.1745024, 0.8451117)
LEFT_WRIST_CAMERA_FORWARD_LOCAL = (0.5053070, 0.1745024, 0.8451117)


@dataclass(frozen=True)
class DualFlexivConfig:
    """Parameters that materially affect the dual-Flexiv simulation.

    The supplied R1/UMI3 CAD export has validated geometry and kinematics but
    no validated rack or gripper inertias.  Robot/scene collision response is
    therefore opt-in; kinematics, position control, rendering and collision
    queries remain available with the conservative default.
    """

    schema_version: int = 1
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    asset_root: str | None = None
    verify_asset_sha256: bool = True
    pose_frame: str = "720"
    base_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    base_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tcp_offset_from_flange_m: tuple[float, float, float] = (0.0, 0.0, 0.17)
    gripper_min_width_m: float = 0.0
    gripper_max_width_m: float = UMI3_MAX_WIDTH_M
    arm_position_gain: float = 0.18
    arm_velocity_gain: float = 0.9
    arm_force_scale: float = 1.0
    gripper_position_gain: float = 0.25
    gripper_velocity_gain: float = 1.0
    gripper_force_n: float = 40.0
    gripper_lateral_friction: float = 1.5
    # The source CAD intentionally omits R1/UMI3 inertias.  PyBullet's implicit
    # fallback (1 kg with a 1 kg*m^2 diagonal for every missing link) makes a
    # finger opening kick the whole arm.  These explicit lightweight values
    # are a stable kinematic-control surrogate, not identified hardware data.
    use_gripper_surrogate_inertias: bool = True
    gripper_base_mass_kg: float = 0.5
    gripper_base_inertia_kg_m2: tuple[float, float, float] = (0.002, 0.002, 0.001)
    gripper_moving_mass_kg: float = 0.08
    gripper_moving_inertia_kg_m2: tuple[float, float, float] = (0.0001, 0.0001, 0.0001)
    joint_limit_margin_rad: float = 0.01
    max_translation_delta_m: float = 0.05
    max_rotation_delta_rad: float = 0.35
    ik_position_tolerance_m: float = 0.015
    ik_orientation_tolerance_rad: float = 0.15
    enable_self_collision: bool = True
    enable_robot_scene_collisions: bool = False
    table_center: tuple[float, float, float] = (0.0, -1.15, 0.66)
    table_half_extents: tuple[float, float, float] = (0.60, 0.40, 0.04)
    table_rgba: tuple[float, float, float, float] = (0.55, 0.32, 0.16, 1.0)
    ground_z_m: float = -0.075
    ground_rgba: tuple[float, float, float, float] = (0.72, 0.75, 0.78, 1.0)
    render_ground: bool = True
    background_rgb: tuple[float, float, float] = (0.88, 0.91, 0.94)
    render_shadows: bool = True
    light_direction: tuple[float, float, float] = (1.8, -2.6, 4.0)
    light_ambient_coeff: float = 0.42
    light_diffuse_coeff: float = 0.68
    light_specular_coeff: float = 0.22
    camera_width: int = 224
    camera_height: int = 224
    camera_fov_deg: float = 62.0
    head_camera_eye: tuple[float, float, float] = (0.0, -2.25, 1.65)
    head_camera_target: tuple[float, float, float] = (0.0, -0.78, 0.82)
    head_camera_up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    wrist_camera_width: int = 288
    wrist_camera_height: int = 384
    wrist_camera_render_size: int = 512
    wrist_camera_fov_deg: float = 145.0
    wrist_camera_circle_radius_ratio: float = 0.48
    right_wrist_camera_eye_local_m: tuple[float, float, float] = RIGHT_WRIST_CAMERA_EYE_LOCAL_M
    left_wrist_camera_eye_local_m: tuple[float, float, float] = LEFT_WRIST_CAMERA_EYE_LOCAL_M
    right_wrist_camera_forward_local: tuple[float, float, float] = RIGHT_WRIST_CAMERA_FORWARD_LOCAL
    left_wrist_camera_forward_local: tuple[float, float, float] = LEFT_WRIST_CAMERA_FORWARD_LOCAL
    wrist_camera_near_m: float = 0.008
    wrist_camera_far_m: float = 1.5
    enable_arm_surface_texture: bool = True
    arm_surface_texture_path: str | None = None
    max_control_steps: int = 1_600

    def __post_init__(self) -> None:
        _ = self.physics.substeps_per_control
        if self.schema_version != 1:
            raise ValueError(f"unsupported DualFlexivConfig schema {self.schema_version}")
        if self.pose_frame not in {"264", "720"}:
            raise ValueError("pose_frame must be '264' or '720'")
        if self.gripper_min_width_m < 0.0 or self.gripper_max_width_m <= self.gripper_min_width_m:
            raise ValueError("gripper width calibration must satisfy 0 <= min < max")
        if self.arm_force_scale <= 0.0 or self.gripper_force_n <= 0.0:
            raise ValueError("motor force scales must be positive")
        if self.gripper_base_mass_kg <= 0.0 or self.gripper_moving_mass_kg <= 0.0:
            raise ValueError("gripper surrogate masses must be positive")
        if any(value <= 0.0 for value in self.gripper_base_inertia_kg_m2):
            raise ValueError("gripper base surrogate inertia must be positive")
        if any(value <= 0.0 for value in self.gripper_moving_inertia_kg_m2):
            raise ValueError("gripper moving surrogate inertia must be positive")
        if not 0.0 <= self.joint_limit_margin_rad < 0.1:
            raise ValueError("joint_limit_margin_rad must be in [0, 0.1)")
        if self.max_translation_delta_m <= 0.0 or self.max_rotation_delta_rad <= 0.0:
            raise ValueError("per-step motion limits must be positive")
        if self.ik_position_tolerance_m <= 0.0 or self.ik_orientation_tolerance_rad <= 0.0:
            raise ValueError("IK tolerances must be positive")
        if self.camera_width <= 0 or self.camera_height <= 0:
            raise ValueError("camera dimensions must be positive")
        if self.wrist_camera_width <= 0 or self.wrist_camera_height <= 0:
            raise ValueError("wrist camera dimensions must be positive")
        if self.wrist_camera_render_size < max(self.wrist_camera_width, self.wrist_camera_height):
            raise ValueError("wrist camera render size must cover its output dimensions")
        if not 0.0 < self.camera_fov_deg < 180.0:
            raise ValueError("head camera FOV must be in (0, 180) degrees")
        if not 0.0 < self.wrist_camera_fov_deg < 180.0:
            raise ValueError("wrist camera FOV must be in (0, 180) degrees")
        if not 0.0 < self.wrist_camera_circle_radius_ratio <= 0.5:
            raise ValueError("wrist fisheye radius ratio must be in (0, 0.5]")
        if not 0.0 < self.wrist_camera_near_m < self.wrist_camera_far_m:
            raise ValueError("wrist clipping planes must satisfy 0 < near < far")
        for name, vector in (
            ("right wrist camera forward", self.right_wrist_camera_forward_local),
            ("left wrist camera forward", self.left_wrist_camera_forward_local),
        ):
            if len(vector) != 3 or sum(value * value for value in vector) < 1e-12:
                raise ValueError(f"{name} must be a non-zero 3-vector")
        if any(value <= 0.0 for value in self.table_half_extents):
            raise ValueError("table half extents must be positive")
        for name, color in (
            ("table_rgba", self.table_rgba),
            ("ground_rgba", self.ground_rgba),
            ("background_rgb", self.background_rgb),
        ):
            if any(not 0.0 <= value <= 1.0 for value in color):
                raise ValueError(f"{name} components must be in [0, 1]")
        if len(self.light_direction) != 3 or sum(value * value for value in self.light_direction) < 1e-12:
            raise ValueError("light_direction must be a non-zero 3-vector")
        if not 0.0 <= self.light_ambient_coeff <= 1.0:
            raise ValueError("light_ambient_coeff must be in [0, 1]")
        if not 0.0 <= self.light_diffuse_coeff <= 1.0:
            raise ValueError("light_diffuse_coeff must be in [0, 1]")
        if not 0.0 <= self.light_specular_coeff <= 1.0:
            raise ValueError("light_specular_coeff must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


__all__ = [
    "LEFT_WRIST_CAMERA_EYE_LOCAL_M",
    "LEFT_WRIST_CAMERA_FORWARD_LOCAL",
    "RIGHT_WRIST_CAMERA_EYE_LOCAL_M",
    "RIGHT_WRIST_CAMERA_FORWARD_LOCAL",
    "DualFlexivConfig",
    "UMI3_MAX_WIDTH_M",
]
