"""Validated configuration for deterministic dual-Franka PyBullet worlds."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PhysicsConfig:
    sim_hz: int = 240
    control_hz: int = 20
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    solver_iterations: int = 150
    contact_erp: float = 0.2
    friction_erp: float = 0.2
    deterministic_overlapping_pairs: int = 1
    settling_steps: int = 120

    @property
    def substeps_per_control(self) -> int:
        if self.sim_hz <= 0 or self.control_hz <= 0 or self.sim_hz % self.control_hz:
            raise ValueError("sim_hz and control_hz must be positive with an integer ratio")
        return self.sim_hz // self.control_hz


@dataclass(frozen=True)
class DualFrankaConfig:
    """All parameters that materially affect the dual-arm simulation."""

    schema_version: int = 1
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    table_half_extents: tuple[float, float, float] = (0.67, 0.58, 0.018)
    table_center: tuple[float, float, float] = (0.0, 0.0, -0.018)
    table_rgba: tuple[float, float, float, float] = (0.77, 0.78, 0.80, 1.0)
    table_lateral_friction: float = 0.9
    ground_z: float = -0.72
    left_base_position: tuple[float, float, float] = (-0.67, 0.0, 0.0)
    left_base_yaw: float = 0.0
    right_base_position: tuple[float, float, float] = (0.67, 0.0, 0.0)
    right_base_yaw: float = 3.141592653589793
    arm_position_gain: float = 0.45
    arm_velocity_gain: float = 1.0
    arm_force_scale: float = 1.0
    gripper_force_n: float = 20.0
    max_gripper_force_n: float = 40.0
    joint_speed_fraction: float = 0.82
    gripper_width_speed_m_s: float = 0.08
    allowed_finger_penetration_m: float = 0.002
    preventive_finger_penetration_fraction: float = 0.5
    forbidden_penetration_tolerance_m: float = 1e-5
    placement_height_tolerance_m: float = 0.005
    placement_linear_speed_m_s: float = 0.02
    placement_angular_speed_rad_s: float = 0.2
    placement_stable_steps: int = 5
    finger_lateral_friction: float = 2.0
    finger_spinning_friction: float = 0.08
    object_lateral_friction: float = 1.2
    object_spinning_friction: float = 0.05
    object_restitution: float = 0.0
    max_translation_delta_m: float = 0.05
    max_rotation_delta_rad: float = 0.15
    min_safe_distance_m: float = 0.006
    # Two hands surrounding the same object during a coordinated handover
    # need a smaller, still strictly positive clearance than free-space arm
    # motion.  Penetration remains forbidden and is checked continuously.
    handover_min_safe_distance_m: float = 0.00025
    warning_distance_m: float = 0.015
    collision_interpolation_rad: float = 0.06
    min_action_scale: float = 0.0625
    ik_position_tolerance_m: float = 0.012
    ik_orientation_tolerance_rad: float = 0.15
    control_settle_tolerance_m: float = 0.008
    camera_width: int = 384
    camera_height: int = 288
    camera_fov_deg: float = 50.0
    # UMI wrist observations are portrait, circular fisheye images.  The
    # calibration below is an explicit equidistant approximation of that
    # observable domain; it is not presented as a factory UMI calibration.
    wrist_camera_width: int = 288
    wrist_camera_height: int = 384
    wrist_camera_render_size: int = 384
    wrist_camera_fov_deg: float = 145.0
    wrist_camera_circle_radius_ratio: float = 0.48
    wrist_camera_mount_z_m: float = 0.0584
    wrist_camera_near_m: float = 0.008
    wrist_camera_far_m: float = 1.5
    max_control_steps: int = 1_600
    terminate_on_success: bool = True

    def __post_init__(self) -> None:
        _ = self.physics.substeps_per_control
        if self.max_control_steps < 1 or self.placement_stable_steps < 1:
            raise ValueError("control horizon and placement stability window must be positive")
        for name in (
            "max_gripper_force_n",
            "joint_speed_fraction",
            "gripper_width_speed_m_s",
            "allowed_finger_penetration_m",
            "forbidden_penetration_tolerance_m",
            "placement_height_tolerance_m",
            "placement_linear_speed_m_s",
            "placement_angular_speed_rad_s",
        ):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.max_gripper_force_n < self.gripper_force_n or self.joint_speed_fraction > 1:
            raise ValueError("invalid actuator force/speed limits")
        if not 0 < self.preventive_finger_penetration_fraction <= 1:
            raise ValueError(
                "preventive finger margin must be a positive fraction of the actual contact gate"
            )
        if self.schema_version != 1:
            raise ValueError(f"unsupported DualFrankaConfig schema {self.schema_version}")
        if not 0.0 < self.min_action_scale <= 1.0:
            raise ValueError("min_action_scale must be in (0, 1]")
        if self.warning_distance_m < self.min_safe_distance_m:
            raise ValueError("warning distance must be at least the safe distance")
        if not 0.0 < self.handover_min_safe_distance_m <= self.min_safe_distance_m:
            raise ValueError("handover clearance must be positive and no larger than normal clearance")
        if self.gripper_force_n <= 0:
            raise ValueError("gripper force must be positive")
        for name, value in (
            ("table_half_extents", self.table_half_extents),
            ("table_center", self.table_center),
            ("left_base_position", self.left_base_position),
            ("right_base_position", self.right_base_position),
        ):
            vector = np.asarray(value, dtype=np.float64)
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError(f"{name} must be a finite 3D vector")
        if np.any(np.asarray(self.table_half_extents) <= 0):
            raise ValueError("table half extents must be positive")
        if self.table_lateral_friction < 0:
            raise ValueError("table lateral friction must be non-negative")
        if self.camera_width <= 0 or self.camera_height <= 0:
            raise ValueError("base camera dimensions must be positive")
        if self.wrist_camera_width <= 0 or self.wrist_camera_height <= 0:
            raise ValueError("wrist camera dimensions must be positive")
        if self.wrist_camera_render_size < max(self.wrist_camera_width, self.wrist_camera_height):
            raise ValueError("wrist camera render size must cover the output dimensions")
        if not 0.0 < self.camera_fov_deg < 180.0:
            raise ValueError("base camera FOV must be in (0, 180) degrees")
        if not 0.0 < self.wrist_camera_fov_deg < 180.0:
            raise ValueError("wrist camera FOV must be in (0, 180) degrees")
        if not 0.0 < self.wrist_camera_circle_radius_ratio <= 0.5:
            raise ValueError("wrist fisheye circle radius ratio must be in (0, 0.5]")
        if not 0.0 < self.wrist_camera_near_m < self.wrist_camera_far_m:
            raise ValueError("wrist camera clipping planes must satisfy 0 < near < far")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


__all__ = ["DualFrankaConfig", "PhysicsConfig"]
