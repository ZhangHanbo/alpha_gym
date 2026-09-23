from __future__ import annotations

from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement import (
    DEFAULT_SCENE,
    ContainerKind,
    SkillKind,
    layout_manifest,
    validate_layout,
    validate_scene,
)
from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.assets import (
    VISUAL_ASSETS,
    asset_manifest,
)
from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.layout import CONTAINERS


def test_layout_is_frozen_to_approved_dimensions_and_containers() -> None:
    validate_layout()
    manifest = layout_manifest()
    half = manifest["table_half_extents_m"]
    assert 2.0 * half[0] == 1.2
    assert 2.0 * half[1] == 0.8
    assert {item["name"] for item in manifest["containers"]} == {
        "open_tray",
        "open_bin",
        "drawer",
    }


def test_default_scene_remains_small_and_rearrangement_only() -> None:
    validate_scene(DEFAULT_SCENE)
    assert len(DEFAULT_SCENE.objects) == 3
    assert DEFAULT_SCENE.skills == {
        SkillKind.PICK,
        SkillKind.PLACE,
        SkillKind.OPEN,
        SkillKind.CLOSE,
    }
    assert {item.target for item in DEFAULT_SCENE.objects} == {
        ContainerKind.OPEN_TRAY,
        ContainerKind.OPEN_BIN,
        ContainerKind.DRAWER,
    }


def test_tray_has_physical_capacity_for_the_frozen_plate() -> None:
    tray = next(item for item in CONTAINERS if item.name == "open_tray")
    plate = VISUAL_ASSETS["plate"]
    # Seven-millimetre walls on both sides leave the collision-free interior.
    inner_x = tray.footprint.size[0] - 2.0 * 0.016
    inner_y = tray.footprint.size[1] - 2.0 * 0.016
    assert inner_x >= plate.extents_m[0] + 0.010
    assert inner_y >= plate.extents_m[1] + 0.010
    assert plate.extents_m[0] < 0.1218  # UMI3 maximum opening


def test_visual_assets_are_household_scans_with_audited_collision_geometry() -> None:
    assert set(VISUAL_ASSETS) == {"plate", "bowl", "mug"}
    manifest = asset_manifest()
    assert all(entry["source"] == "Google Scanned Objects via Kubric" for entry in manifest["objects"])
    assert {entry["collision_policy"] for entry in manifest["objects"]} == {
        "conservative cylindrical plate-carrier proxy",
        "conservative convex-box bowl proxy",
        "conservative convex-box mug proxy",
    }
