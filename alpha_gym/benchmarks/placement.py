"""Shared, simulator-independent predicates for released tabletop placement."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class PlacementCriteria:
    height_tolerance_m: float = 0.005
    max_linear_speed_m_s: float = 0.02
    max_angular_speed_rad_s: float = 0.2
    stable_steps: int = 5
    contact_force_threshold_n: float = 1e-4


def placement_checks(
    *,
    pose: np.ndarray,
    linear_velocity: np.ndarray,
    angular_velocity: np.ndarray,
    half_extent_m: float,
    target: np.ndarray,
    xy_tolerance_m: float,
    support_force_n: float,
    robot_contact_force_n: float,
    criteria: PlacementCriteria,
) -> dict[str, bool]:
    """No time accumulation here: offline validators use this exact predicate."""
    pose = np.asarray(pose, dtype=np.float64)
    w, x, y, z = pose[3:]
    vertical_half_extent = half_extent_m * float(
        np.abs([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]).sum()
    )
    support_height = float(target[2]) - half_extent_m
    bottom_height = float(pose[2]) - vertical_half_extent
    return {
        "finite": bool(
            np.isfinite(
                np.r_[pose, linear_velocity, angular_velocity, support_force_n, robot_contact_force_n]
            ).all()
        ),
        "unit_quaternion": bool(abs(float(np.linalg.norm(pose[3:])) - 1.0) < 1e-4),
        "in_target": bool(np.max(np.abs(pose[:2] - np.asarray(target)[:2])) <= xy_tolerance_m),
        "at_support_height": abs(bottom_height - support_height) <= criteria.height_tolerance_m,
        "supported": support_force_n > criteria.contact_force_threshold_n,
        "released": robot_contact_force_n <= criteria.contact_force_threshold_n,
        "linear_rest": float(np.linalg.norm(linear_velocity)) <= criteria.max_linear_speed_m_s,
        "angular_rest": float(np.linalg.norm(angular_velocity)) <= criteria.max_angular_speed_rad_s,
    }


class PlacementTracker:
    """Count consecutive physical observations, not calls to a predicate."""

    def __init__(self, criteria: PlacementCriteria) -> None:
        self.criteria = criteria
        self.reset()

    def reset(self) -> None:
        self.last_step = -1
        self.stable_count = 0
        self.checks: dict[str, bool] = {}

    def update(self, step: int, checks: dict[str, bool]) -> None:
        if step == self.last_step:
            return
        if step < self.last_step:
            raise ValueError("placement clock moved backwards without reset")
        previous = self.stable_count if step == self.last_step + 1 else 0
        self.stable_count = previous + 1 if checks and all(checks.values()) else 0
        self.last_step = step
        self.checks = checks

    @property
    def success(self) -> bool:
        return self.stable_count >= self.criteria.stable_steps

    def report(self) -> dict:
        return {
            "checks": self.checks.copy(),
            "stable_steps": self.stable_count,
            "success": self.success,
            "criteria": asdict(self.criteria),
        }


def trajectory_placement_valid(
    arrays,
    *,
    object_id: int,
    end_index: int,
    half_extent_m: float,
    target: np.ndarray,
    xy_tolerance_m: float,
    criteria: PlacementCriteria,
) -> bool:
    """Use the same release/contact/height/stability contract for saved trajectories."""
    start = end_index - criteria.stable_steps + 1
    if start < 0:
        return False
    if not np.all(np.diff(arrays["control_step"][start : end_index + 1]) == 1):
        return False
    for i in range(start, end_index + 1):
        checks = placement_checks(
            pose=arrays["object_pose_wxyz"][i, object_id],
            linear_velocity=arrays["object_velocity"][i, object_id, :3],
            angular_velocity=arrays["object_velocity"][i, object_id, 3:],
            half_extent_m=half_extent_m,
            target=target,
            xy_tolerance_m=xy_tolerance_m,
            support_force_n=arrays["object_support_force_n"][i, object_id],
            robot_contact_force_n=arrays["object_robot_contact_force_n"][i, object_id],
            criteria=criteria,
        )
        if not all(checks.values()):
            return False
    return True
