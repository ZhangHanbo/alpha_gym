"""Audited visual and collision assets for the tabletop rearrangement scene.

When the separately downloaded GSO cache is present, the world uses its
textured scan for rendering and its prepared convex components for collision.
A deterministic primitive fallback keeps the simulation runnable on a clean
machine, but the canonical physics audit requires the convex components.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VisualAsset:
    object_kind: str
    asset_id: str
    source: str
    license_id: str
    relative_mesh: Path
    relative_texture: Path
    relative_collision_mesh: Path
    mesh_scale_xyz: tuple[float, float, float]
    extents_m: tuple[float, float, float]
    source_bounds_min_m: tuple[float, float, float]
    source_bounds_max_m: tuple[float, float, float]
    mass_kg: float


DEFAULT_CACHE_ROOT = (
    Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    / "alpha_gym/dual_flexiv_tabletop_rearrangement/v1"
)

VISUAL_ASSETS = {
    "bowl": VisualAsset(
        "bowl",
        "gso_Threshold_Bead_Cereal_Bowl_White",
        "Google Scanned Objects via Kubric",
        "CC-BY-SA-4.0",
        Path("gso/extracted/Threshold_Bead_Cereal_Bowl_White/visual_geometry.obj"),
        Path("gso/extracted/Threshold_Bead_Cereal_Bowl_White/texture.png"),
        Path("gso/extracted/Threshold_Bead_Cereal_Bowl_White/collision_geometry.obj"),
        # Calibrated as an 88 mm household condiment bowl so it admits a
        # standard external parallel-jaw grasp within UMI3's 121.8 mm opening.
        (0.52, 0.52, 0.78),
        (0.088276, 0.086489, 0.055165),
        (-0.0846163684, -0.0832870914, -0.0324174445),
        (0.0851446316, 0.0830379086, 0.0383065555),
        0.12,
    ),
    "mug": VisualAsset(
        "mug",
        "gso_Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White",
        "Google Scanned Objects via Kubric",
        "CC-BY-SA-4.0",
        Path("gso/extracted/Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White/visual_geometry.obj"),
        Path("gso/extracted/Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White/texture.png"),
        Path("gso/extracted/Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White/collision_geometry.obj"),
        (1.0, 1.0, 1.0),
        (0.130740, 0.096522, 0.114624),
        (-0.0783220684, -0.0482494509, -0.0563420648),
        (0.0524179316, 0.0482725491, 0.0582819352),
        0.10,
    ),
    "plate": VisualAsset(
        "plate",
        "gso_Threshold_Bistro_Ceramic_Dinner_Plate_Ruby_Ring",
        "Google Scanned Objects via Kubric",
        "CC-BY-SA-4.0",
        Path("gso/extracted/Threshold_Bistro_Ceramic_Dinner_Plate_Ruby_Ring/visual_geometry.obj"),
        Path("gso/extracted/Threshold_Bistro_Ceramic_Dinner_Plate_Ruby_Ring/texture.png"),
        Path("gso/extracted/Threshold_Bistro_Ceramic_Dinner_Plate_Ruby_Ring/collision_geometry.obj"),
        # The source dinner plate is represented as a 93 mm side plate.  The
        # convex-decomposition bounds are wider than the visual-mesh metadata,
        # so 0.34 leaves real clearance inside the UMI3's measured 121.8 mm
        # maximum opening.  Z is retained at 0.75 scale, yielding a 25 mm
        # lightweight melamine side plate with enough visible side wall for a parallel-jaw
        # grasp.  Its collision layer is the conservative cylindrical proxy
        # used by the benchmark rather than the scan's sloped convex rim.
        (0.34, 0.34, 0.75),
        (0.093333, 0.093150, 0.024974),
        (-0.1484690082, -0.1332293677, -0.0125373320),
        (0.1260229918, 0.1407446323, 0.0207606680),
        0.06,
    ),
}


def asset_cache_root(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    configured = os.environ.get("ALPHA_GYM_TABLETOP_REARRANGEMENT_ASSET_DIR")
    return Path(configured).expanduser().resolve() if configured else DEFAULT_CACHE_ROOT.resolve()


def resolve_visual_asset(object_kind: str, *, root: str | Path | None = None) -> tuple[Path, Path] | None:
    try:
        asset = VISUAL_ASSETS[object_kind]
    except KeyError as exc:
        raise KeyError(f"unknown visual-asset kind {object_kind!r}") from exc
    cache = asset_cache_root(root)
    mesh = cache / asset.relative_mesh
    texture = cache / asset.relative_texture
    if not mesh.is_file() or not texture.is_file():
        return None
    return mesh, texture


def resolve_collision_parts(object_kind: str, *, root: str | Path | None = None) -> tuple[Path, ...]:
    """Return the audited convex decomposition generated from the GSO mesh.

    GSO stores all convex components in one OBJ.  PyBullet otherwise computes
    one convex hull for a dynamic mesh and seals bowl/mug cavities.  The asset
    preparation step splits the connected, watertight components into this
    sibling directory so the runtime can preserve the original decomposition.
    """

    try:
        asset = VISUAL_ASSETS[object_kind]
    except KeyError as exc:
        raise KeyError(f"unknown collision-asset kind {object_kind!r}") from exc
    cache = asset_cache_root(root)
    parts_dir = cache / asset.relative_collision_mesh.parent / "collision_parts"
    return tuple(sorted(parts_dir.glob("*.obj"))) if parts_dir.is_dir() else ()


def table_texture_path(*, root: str | Path | None = None) -> Path | None:
    del root
    path = Path(__file__).with_name("assets") / "tabletop_oak.png"
    return path if path.is_file() else None


def asset_manifest(*, root: str | Path | None = None) -> dict[str, object]:
    cache = asset_cache_root(root)
    entries: list[dict[str, object]] = []
    for kind, asset in sorted(VISUAL_ASSETS.items()):
        resolved = resolve_visual_asset(kind, root=cache)
        entries.append(
            {
                "kind": kind,
                "asset_id": asset.asset_id,
                "source": asset.source,
                "license": asset.license_id,
                "mesh_scale_xyz": asset.mesh_scale_xyz,
                "visual_mesh": str(resolved[0]) if resolved else None,
                "texture": str(resolved[1]) if resolved else None,
                "available": resolved is not None,
                "collision_policy": (
                    "conservative cylindrical plate-carrier proxy"
                    if kind == "plate"
                    else "conservative convex-box bowl proxy"
                    if kind == "bowl"
                    else "conservative convex-box mug proxy"
                    if kind == "mug"
                    else (
                        "GSO convex decomposition"
                        if resolve_collision_parts(kind, root=cache)
                        else "audited primitive fallback"
                    )
                ),
                "dynamics_policy": "explicit benchmark mass and primitive inertia",
            }
        )
    table_texture = table_texture_path(root=cache)
    return {
        "schema": "alpha_gym.dual_flexiv.tabletop_rearrangement.assets.v1",
        "cache_root": str(cache),
        "objects": entries,
        "table_texture": str(table_texture) if table_texture else None,
        "table_texture_license": "project-authored",
    }


__all__ = [
    "DEFAULT_CACHE_ROOT",
    "VISUAL_ASSETS",
    "VisualAsset",
    "asset_cache_root",
    "asset_manifest",
    "resolve_visual_asset",
    "resolve_collision_parts",
    "table_texture_path",
]
