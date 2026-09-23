"""Small, legible scene specification centered on object rearrangement."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.assets import VISUAL_ASSETS
from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.layout import (
    LEFT_SPAWN_ZONE,
    RIGHT_SPAWN_ZONE,
)


class ObjectKind(str, Enum):
    PLATE = "plate"
    BOWL = "bowl"
    MUG = "mug"


class ContainerKind(str, Enum):
    OPEN_TRAY = "open_tray"
    OPEN_BIN = "open_bin"
    DRAWER = "drawer"


class SkillKind(str, Enum):
    PICK = "PICK"
    PLACE = "PLACE"
    OPEN = "OPEN"
    CLOSE = "CLOSE"


@dataclass(frozen=True)
class ObjectPlacement:
    object_id: str
    kind: ObjectKind
    initial_xy_m: tuple[float, float]
    yaw_rad: float
    target: ContainerKind

    @property
    def radius_m(self) -> float:
        extents = VISUAL_ASSETS[self.kind.value].extents_m
        return max(extents[0], extents[1]) / 2.0


@dataclass(frozen=True)
class RearrangementScene:
    scene_id: str
    instruction_zh: str
    instruction_en: str
    objects: tuple[ObjectPlacement, ...]
    drawer_initially_open: bool = False

    @property
    def skills(self) -> frozenset[SkillKind]:
        result = {SkillKind.PICK, SkillKind.PLACE}
        if any(item.target is ContainerKind.DRAWER for item in self.objects):
            result.update((SkillKind.OPEN, SkillKind.CLOSE))
        return frozenset(result)


DEFAULT_SCENE = RearrangementScene(
    scene_id="layout_v1_three_object_sort",
    instruction_zh="把盘子放入托盘、碗放入收纳盒、杯子放入抽屉并关好。",
    instruction_en="Place the plate in the tray, the bowl in the bin, and the mug in the drawer.",
    objects=(
        ObjectPlacement("plate_0", ObjectKind.PLATE, (-0.42, -1.23), 0.08, ContainerKind.OPEN_TRAY),
        ObjectPlacement("mug_0", ObjectKind.MUG, (-0.31, -1.10), 0.0, ContainerKind.DRAWER),
        ObjectPlacement("bowl_0", ObjectKind.BOWL, (0.46, -1.12), 0.23, ContainerKind.OPEN_BIN),
    ),
)


def validate_scene(scene: RearrangementScene) -> None:
    if not 1 <= len(scene.objects) <= 3:
        raise ValueError("a v1 rearrangement scene must contain 1-3 target objects")
    if len({item.object_id for item in scene.objects}) != len(scene.objects):
        raise ValueError("object IDs must be unique")
    for item in scene.objects:
        if not (
            LEFT_SPAWN_ZONE.contains_disc(item.initial_xy_m, item.radius_m)
            or RIGHT_SPAWN_ZONE.contains_disc(item.initial_xy_m, item.radius_m)
        ):
            raise ValueError(f"object {item.object_id} does not fit an approved spawn zone")
    for index, left in enumerate(scene.objects):
        for right in scene.objects[index + 1 :]:
            distance = math.dist(left.initial_xy_m, right.initial_xy_m)
            if distance < left.radius_m + right.radius_m + 0.015:
                raise ValueError(f"objects {left.object_id} and {right.object_id} overlap at reset")


validate_scene(DEFAULT_SCENE)


__all__ = [
    "DEFAULT_SCENE",
    "ContainerKind",
    "ObjectKind",
    "ObjectPlacement",
    "RearrangementScene",
    "SkillKind",
    "validate_scene",
]
