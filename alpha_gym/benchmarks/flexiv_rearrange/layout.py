"""Frozen physical layout for the compact dual-Flexiv rearrangement scene."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

TABLE_CENTER_M = (0.0, -1.05, 0.66)
TABLE_HALF_EXTENTS_M = (0.60, 0.40, 0.04)
TABLE_SURFACE_Z_M = TABLE_CENTER_M[2] + TABLE_HALF_EXTENTS_M[2]


@dataclass(frozen=True)
class AABB2:
    """Axis-aligned footprint in world x/y coordinates."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def __post_init__(self) -> None:
        if self.x_min >= self.x_max or self.y_min >= self.y_max:
            raise ValueError("AABB2 limits must be strictly increasing")

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x_min + self.x_max) / 2.0, (self.y_min + self.y_max) / 2.0)

    @property
    def size(self) -> tuple[float, float]:
        return (self.x_max - self.x_min, self.y_max - self.y_min)

    def contains_disc(self, xy: tuple[float, float], radius: float = 0.0) -> bool:
        return (
            self.x_min + radius <= xy[0] <= self.x_max - radius
            and self.y_min + radius <= xy[1] <= self.y_max - radius
        )

    def overlaps(self, other: AABB2, *, clearance: float = 0.0) -> bool:
        return not (
            self.x_max + clearance <= other.x_min
            or other.x_max + clearance <= self.x_min
            or self.y_max + clearance <= other.y_min
            or other.y_max + clearance <= self.y_min
        )


@dataclass(frozen=True)
class ContainerPlacement:
    name: str
    footprint: AABB2
    yaw_rad: float = 0.0


TABLE_FOOTPRINT = AABB2(-0.60, 0.60, -1.45, -0.65)
LEFT_SPAWN_ZONE = AABB2(-0.56, -0.24, -1.42, -1.02)
RIGHT_SPAWN_ZONE = AABB2(0.24, 0.56, -1.42, -1.01)
SHARED_REARRANGEMENT_ZONE = AABB2(-0.18, 0.18, -0.94, -0.73)
DRAWER_SWEEP_EXCLUSION = AABB2(-0.20, 0.20, -1.22, -0.97)

CONTAINERS = (
    # The tray has a 288 x 288 mm collision-free interior.  This is large
    # enough for the frozen 274.5 mm plate with at least 5 mm planar clearance
    # on every side; the previous 252 x 172 mm tray could never satisfy T08.
    ContainerPlacement("open_tray", AABB2(-0.58, -0.26, -0.99, -0.67)),
    ContainerPlacement("open_bin", AABB2(0.26, 0.58, -0.99, -0.67)),
    ContainerPlacement("drawer", AABB2(-0.20, 0.20, -1.43, -1.20), yaw_rad=math.pi),
)


def validate_layout() -> None:
    """Fail closed if a future edit breaks the approved top-view geometry."""

    expected_width = 2.0 * TABLE_HALF_EXTENTS_M[0]
    expected_depth = 2.0 * TABLE_HALF_EXTENTS_M[1]
    if abs(expected_width - 1.20) > 1e-12 or abs(expected_depth - 0.80) > 1e-12:
        raise AssertionError("the v1 table must remain exactly 1.2 m x 0.8 m")

    interior = AABB2(
        TABLE_FOOTPRINT.x_min + 0.02,
        TABLE_FOOTPRINT.x_max - 0.02,
        TABLE_FOOTPRINT.y_min + 0.02,
        TABLE_FOOTPRINT.y_max - 0.02,
    )
    for placement in CONTAINERS:
        footprint = placement.footprint
        if not (
            interior.contains_disc((footprint.x_min, footprint.y_min))
            and interior.contains_disc((footprint.x_max, footprint.y_max))
        ):
            raise AssertionError(f"container {placement.name} leaves the tabletop")

    for spawn in (LEFT_SPAWN_ZONE, RIGHT_SPAWN_ZONE, SHARED_REARRANGEMENT_ZONE):
        if spawn.overlaps(DRAWER_SWEEP_EXCLUSION):
            raise AssertionError("an object spawn zone intersects the drawer swept volume")

    for index, left in enumerate(CONTAINERS):
        for right in CONTAINERS[index + 1 :]:
            if left.footprint.overlaps(right.footprint, clearance=0.015):
                raise AssertionError(f"containers {left.name} and {right.name} lack clearance")


def layout_manifest() -> dict[str, object]:
    validate_layout()
    return {
        "schema": "alpha_gym.dual_flexiv.tabletop_rearrangement.layout.v1",
        "table_center_m": TABLE_CENTER_M,
        "table_half_extents_m": TABLE_HALF_EXTENTS_M,
        "table_surface_z_m": TABLE_SURFACE_Z_M,
        "table_footprint": asdict(TABLE_FOOTPRINT),
        "spawn_zones": {
            "left": asdict(LEFT_SPAWN_ZONE),
            "right": asdict(RIGHT_SPAWN_ZONE),
            "shared": asdict(SHARED_REARRANGEMENT_ZONE),
        },
        "drawer_sweep_exclusion": asdict(DRAWER_SWEEP_EXCLUSION),
        "containers": [
            {"name": item.name, "footprint": asdict(item.footprint), "yaw_rad": item.yaw_rad}
            for item in CONTAINERS
        ],
    }


validate_layout()


__all__ = [
    "CONTAINERS",
    "DRAWER_SWEEP_EXCLUSION",
    "LEFT_SPAWN_ZONE",
    "RIGHT_SPAWN_ZONE",
    "SHARED_REARRANGEMENT_ZONE",
    "TABLE_CENTER_M",
    "TABLE_FOOTPRINT",
    "TABLE_HALF_EXTENTS_M",
    "TABLE_SURFACE_Z_M",
    "AABB2",
    "ContainerPlacement",
    "layout_manifest",
    "validate_layout",
]
