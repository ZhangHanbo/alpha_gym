"""Build material-preserving visual and collision LODs for the R1/UMI3 asset.

The source asset is intentionally left untouched.  The output is a complete,
loadable asset bundle with identical URDF links, joints, origins, TCP frames,
and arm meshes.  The R1 rack and UMI3 visual meshes use surface-preserving
quadric edge-collapse decimation.  Collision files use independently
simplified convex components at a lower face budget, while the benchmark's
explicit fingertip adapters provide the task-contact surfaces.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pymeshlab
import trimesh

SOURCE_SCHEMA = "umi3.r1_dual_flexiv_umi3.urdf_export.v1"
LOD_SCHEMA = "umi3.r1_dual_flexiv_umi3.visual_lod.v1"
GEOMETRY_LOD_REVISION = 5
URDF_RELATIVE_PATH = Path("urdf/r1_dual_flexiv_umi3.urdf")
SOURCE_URDF_SHA256 = "c79351b02350e561cf18dae2ae1a62b3370ac8391b8ca27089118045a5ee19a5"
DEFAULT_OUTPUT_ROOT = (
    Path(__file__).resolve().parents[1] / "assets/r1_dual_flexiv_umi3_lod_v1"
)
ADAPTER_VISUALS = {
    "compact": Path("meshes/grippers/contact_pad_compact.obj"),
    "support_negative": Path("meshes/grippers/contact_pad_support_negative.obj"),
    "support_positive_connected": Path(
        "meshes/grippers/contact_pad_support_positive_connected.obj"
    ),
}
ADAPTER_SPECS: dict[str, dict[str, Any]] = {
    "left_gripper_base": {
        "origin": (0.022, 0.0, 0.205),
        "visual": "compact",
        "collision_parts": ((0.0, 0.0, 0.0, 0.009, 0.022, 0.018),),
    },
    "left_gripper_moving_finger": {
        "origin": (0.0, 0.0, 0.108),
        "visual": "compact",
        "collision_parts": ((0.0, 0.0, 0.0, 0.009, 0.022, 0.018),),
    },
    "right_gripper_base": {
        "origin": (0.022, 0.0, 0.205),
        "visual": "compact",
        "support_visual": "support_negative",
        "collision_parts": (
            (0.0, 0.0, 0.0, 0.009, 0.022, 0.018),
            (-0.007, 0.0, 0.0375, 0.008, 0.005, 0.0195),
            (-0.014, 0.0, 0.060, 0.018, 0.022, 0.003),
        ),
    },
    "right_gripper_moving_finger": {
        "origin": (-0.005, 0.0, 0.150),
        "visual": "compact",
        "support_visual": "support_positive_connected",
        "collision_parts": (
            (0.0, 0.0, 0.0, 0.009, 0.022, 0.018),
            (0.007, 0.0, 0.0375, 0.008, 0.005, 0.0195),
            (0.014, 0.0, 0.060, 0.018, 0.022, 0.003),
            (0.0, 0.0, -0.0395, 0.006, 0.005, 0.0215),
        ),
    },
}


@dataclass(frozen=True)
class LodTarget:
    relative_source: Path
    target_faces: int
    collision_target_faces: int
    min_component_faces: int
    max_bound_error_m: float
    strategy: str
    collision_strategy: str

    @property
    def relative_output(self) -> Path:
        return self.relative_source.with_suffix(".lod.obj")

    @property
    def relative_collision(self) -> Path:
        return self.relative_source.with_suffix(".collision.obj")


LOD_TARGETS = (
    LodTarget(
        Path("meshes/r1/r1_rack.obj"),
        4_000,
        30_000,
        10,
        0.035,
        "quadric_edge_collapse",
        "simplified_per_source_object_convex_hulls",
    ),
    LodTarget(
        Path("meshes/grippers/left_gripper_base.obj"),
        2_200,
        290_000,
        12,
        0.035,
        "quadric_edge_collapse",
        "per_source_object_convex_hulls",
    ),
    LodTarget(
        Path("meshes/grippers/left_gripper_moving_finger.obj"),
        700,
        50_000,
        16,
        0.015,
        "quadric_edge_collapse",
        "per_source_object_convex_hulls",
    ),
    LodTarget(
        Path("meshes/grippers/right_gripper_base.obj"),
        2_200,
        290_000,
        12,
        0.035,
        "quadric_edge_collapse",
        "per_source_object_convex_hulls",
    ),
    LodTarget(
        Path("meshes/grippers/right_gripper_moving_finger.obj"),
        700,
        50_000,
        16,
        0.015,
        "quadric_edge_collapse",
        "per_source_object_convex_hulls",
    ),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_int(value: object) -> int:
    return int(cast(Any, value))


def _as_float(value: object) -> float:
    return float(cast(Any, value))


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(payload)
        temporary = Path(stream.name)
    temporary.replace(path)


def _copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
    shutil.copy2(source, temporary)
    temporary.replace(destination)


def _file_inventory(root: Path) -> dict[str, dict[str, object]]:
    return {
        path.relative_to(root).as_posix(): {
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }


def _safe_name(value: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return cleaned or fallback


def _write_obj(path: Path, meshes: list[trimesh.Trimesh], material_library: str) -> None:
    lines = ["# alpha_gym R1/UMI3 visual LOD v1", f"mtllib {material_library}", ""]
    vertex_offset = 1
    normal_offset = 1
    for index, mesh in enumerate(meshes):
        object_name = _safe_name(str(mesh.metadata.get("name", "")), f"object_{index:03d}")
        material = getattr(getattr(mesh.visual, "material", None), "name", None) or "default"
        lines.extend(
            (f"o {object_name}", f"usemtl {_safe_name(str(material), 'default')}", "s 1")
        )
        lines.extend(f"v {x:.9f} {y:.9f} {z:.9f}" for x, y, z in np.asarray(mesh.vertices))
        lines.extend(
            f"vn {x:.9f} {y:.9f} {z:.9f}" for x, y, z in np.asarray(mesh.vertex_normals)
        )
        lines.extend(
            "f "
            + " ".join(
                f"{int(vertex) + vertex_offset}//{int(vertex) + normal_offset}" for vertex in face
            )
            for face in np.asarray(mesh.faces)
        )
        lines.append("")
        vertex_offset += len(mesh.vertices)
        normal_offset += len(mesh.vertices)
    _atomic_bytes(path, ("\n".join(lines) + "\n").encode("utf-8"))


def _write_collision_obj(path: Path, meshes: list[trimesh.Trimesh]) -> None:
    """Write convex components without merging away the source part topology."""

    lines = ["# alpha_gym R1/UMI3 compound convex collision v1", ""]
    vertex_offset = 1
    for index, mesh in enumerate(meshes):
        object_name = _safe_name(str(mesh.metadata.get("name", "")), f"part_{index:03d}")
        lines.append(f"o {object_name}")
        lines.extend(f"v {x:.9f} {y:.9f} {z:.9f}" for x, y, z in np.asarray(mesh.vertices))
        lines.extend(
            "f " + " ".join(str(int(vertex) + vertex_offset) for vertex in face)
            for face in np.asarray(mesh.faces)
        )
        lines.append("")
        vertex_offset += len(mesh.vertices)
    _atomic_bytes(path, ("\n".join(lines) + "\n").encode("utf-8"))


def _extruded_rectangle_union(
    rectangles: tuple[tuple[float, float, float, float], ...],
    *,
    half_width_y: float,
) -> trimesh.Trimesh:
    """Create one watertight low-poly adapter from overlapping x/z boxes."""

    x_breaks = sorted(
        {round(value, 12) for cx, _, hx, _ in rectangles for value in (cx - hx, cx + hx)}
    )
    z_breaks = sorted(
        {round(value, 12) for _, cz, _, hz in rectangles for value in (cz - hz, cz + hz)}
    )
    active = np.zeros((len(x_breaks) - 1, len(z_breaks) - 1), dtype=bool)
    for ix, (x0, x1) in enumerate(zip(x_breaks, x_breaks[1:])):
        for iz, (z0, z1) in enumerate(zip(z_breaks, z_breaks[1:])):
            x_mid = 0.5 * (x0 + x1)
            z_mid = 0.5 * (z0 + z1)
            active[ix, iz] = any(
                abs(x_mid - cx) <= hx and abs(z_mid - cz) <= hz
                for cx, cz, hx, hz in rectangles
            )

    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    vertex_index: dict[tuple[float, float, float], int] = {}

    def index(point: tuple[float, float, float]) -> int:
        if point not in vertex_index:
            vertex_index[point] = len(vertices)
            vertices.append(point)
        return vertex_index[point]

    def quad(points: tuple[tuple[float, float, float], ...]) -> None:
        a, b, c, d = (index(point) for point in points)
        faces.extend(((a, b, c), (a, c, d)))

    y0, y1 = -half_width_y, half_width_y
    for ix, (x0, x1) in enumerate(zip(x_breaks, x_breaks[1:])):
        for iz, (z0, z1) in enumerate(zip(z_breaks, z_breaks[1:])):
            if not active[ix, iz]:
                continue
            quad(((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)))
            quad(((x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)))
            if ix == 0 or not active[ix - 1, iz]:
                quad(((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)))
            if ix == active.shape[0] - 1 or not active[ix + 1, iz]:
                quad(((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)))
            if iz == 0 or not active[ix, iz - 1]:
                quad(((x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)))
            if iz == active.shape[1] - 1 or not active[ix, iz + 1]:
                quad(((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)))
    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=True,
    )
    if not mesh.is_watertight:
        raise RuntimeError("fingertip adapter visual must be watertight")
    return mesh


def _write_plain_visual_obj(path: Path, meshes: list[trimesh.Trimesh]) -> None:
    lines = ["# alpha_gym connected UMI3 fingertip adapter visual v1", "o fingertip_adapter", "s 1"]
    vertex_offset = 1
    normal_offset = 1
    for mesh in meshes:
        lines.extend(f"v {x:.9f} {y:.9f} {z:.9f}" for x, y, z in np.asarray(mesh.vertices))
        lines.extend(
            f"vn {x:.9f} {y:.9f} {z:.9f}" for x, y, z in np.asarray(mesh.vertex_normals)
        )
        lines.extend(
            "f "
            + " ".join(
                f"{int(vertex) + vertex_offset}//{int(vertex) + normal_offset}" for vertex in face
            )
            for face in np.asarray(mesh.faces)
        )
        vertex_offset += len(mesh.vertices)
        normal_offset += len(mesh.vertices)
    _atomic_bytes(path, ("\n".join(lines) + "\n").encode("utf-8"))


def _build_adapter_visuals(output_root: Path) -> dict[str, dict[str, object]]:
    """Build single-piece visuals matching the compound collision envelopes."""

    compact_main = ((0.0, 0.0, 0.009, 0.018),)
    def support(
        inward: float, *, connect_to_mount: bool
    ) -> tuple[tuple[float, float, float, float], ...]:
        result: list[tuple[float, float, float, float]] = [
            (inward * 0.5, 0.0375, 0.008, 0.0195),
            (inward, 0.060, 0.018, 0.003),
        ]
        if connect_to_mount:
            result.append((0.0, -0.0395, 0.006, 0.0215))
        return tuple(result)

    geometry = {
        "compact": _extruded_rectangle_union(compact_main, half_width_y=0.022),
        "support_negative": _extruded_rectangle_union(
            support(-0.014, connect_to_mount=False), half_width_y=0.022
        ),
        "support_positive_connected": _extruded_rectangle_union(
            support(0.014, connect_to_mount=True), half_width_y=0.022
        ),
    }
    result: dict[str, dict[str, object]] = {}
    for name, mesh in geometry.items():
        relative = ADAPTER_VISUALS[name]
        destination = output_root / relative
        _write_plain_visual_obj(destination, [mesh])
        result[name] = {
            "output": relative.as_posix(),
            "output_sha256": _sha256(destination),
            "output_faces": int(len(mesh.faces)),
            "watertight": bool(mesh.is_watertight),
            "connected_by_overlap": True,
        }
    return result


def _allocate_component_budgets(
    meshes: list[trimesh.Trimesh],
    *,
    total_faces: int,
    min_component_faces: int,
) -> np.ndarray:
    """Allocate a deterministic face budget without deleting small CAD parts."""

    source_faces = np.asarray([len(mesh.faces) for mesh in meshes], dtype=np.int64)
    if int(source_faces.sum()) <= total_faces:
        return source_faces
    budgets = np.minimum(source_faces, int(min_component_faces))
    if int(budgets.sum()) > total_faces:
        raise ValueError(
            f"minimum component budget {int(budgets.sum())} exceeds target {total_faces}"
        )
    capacities = source_faces - budgets
    weights = np.asarray(
        [max(float(mesh.area), 1e-12) ** 0.5 for mesh in meshes],
        dtype=np.float64,
    )
    remaining = int(total_faces - budgets.sum())
    while remaining and np.any(capacities > 0):
        active = capacities > 0
        shares = remaining * (weights * active) / float((weights * active).sum())
        additions = np.minimum(capacities, np.floor(shares).astype(np.int64))
        if not np.any(additions):
            order = np.argsort(-(shares - np.floor(shares)), kind="stable")
            for index in order:
                if remaining == 0:
                    break
                if capacities[index] > 0:
                    additions[index] += 1
                    remaining -= 1
        else:
            remaining -= int(additions.sum())
        budgets += additions
        capacities -= additions
    return budgets


def _decimate_component(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    """Decimate one material-homogeneous CAD component with MeshLab QEM."""

    if len(mesh.faces) <= target_faces:
        return mesh.copy()
    mesh_set = pymeshlab.MeshSet()
    mesh_set.add_mesh(
        pymeshlab.Mesh(
            vertex_matrix=np.asarray(mesh.vertices, dtype=np.float64),
            face_matrix=np.asarray(mesh.faces, dtype=np.int32),
        )
    )
    mesh_set.meshing_decimation_quadric_edge_collapse(
        targetfacenum=int(target_faces),
        qualitythr=0.5,
        preserveboundary=False,
        preservenormal=True,
        preservetopology=False,
        optimalplacement=True,
        planarquadric=True,
        autoclean=True,
    )
    output = mesh_set.current_mesh()
    result = trimesh.Trimesh(
        vertices=np.asarray(output.vertex_matrix(), dtype=np.float64),
        faces=np.asarray(output.face_matrix(), dtype=np.int64),
        process=False,
    )
    result.metadata.update(mesh.metadata)
    if mesh.visual is not None:
        result.visual = mesh.visual.copy()
    if not len(result.faces) or not np.isfinite(result.vertices).all():
        raise RuntimeError("quadric decimation produced invalid geometry")
    return result


def _decimate_meshes(
    meshes: list[trimesh.Trimesh],
    *,
    target_faces: int,
    min_component_faces: int,
) -> list[trimesh.Trimesh]:
    budgets = _allocate_component_budgets(
        meshes,
        total_faces=target_faces,
        min_component_faces=min_component_faces,
    )
    return [
        _decimate_component(mesh, int(budget))
        for mesh, budget in zip(meshes, budgets, strict=True)
    ]


def _simplify_convex_components(
    meshes: list[trimesh.Trimesh],
    *,
    target_faces: int,
    min_component_faces: int,
) -> list[trimesh.Trimesh]:
    """Reduce convex components and re-convexify each result for stable contact."""

    hulls = [mesh.convex_hull for mesh in meshes]
    budgets = _allocate_component_budgets(
        hulls,
        total_faces=target_faces,
        min_component_faces=min_component_faces,
    )
    simplified = []
    for hull, budget in zip(hulls, budgets, strict=True):
        result = _decimate_component(hull, int(budget)).convex_hull
        result.metadata.update(hull.metadata)
        simplified.append(result)
    return simplified


def _build_collision_mesh(
    source: Path,
    destination: Path,
    target: LodTarget,
) -> dict[str, object]:
    """Build a low-poly collision mesh without sealing gripper apertures."""

    scene = cast(Any, trimesh.load(
        source,
        force="scene",
        process=False,
        split_objects=True,
        group_material=False,
    ))
    source_meshes = list(scene.dump())
    if target.collision_strategy == "quadric_edge_collapse":
        collision_meshes = _decimate_meshes(
            source_meshes,
            target_faces=target.collision_target_faces,
            min_component_faces=max(12, target.min_component_faces // 2),
        )
    elif target.collision_strategy == "per_source_object_convex_hulls":
        collision_meshes = [mesh.convex_hull for mesh in source_meshes]
    elif target.collision_strategy == "simplified_per_source_object_convex_hulls":
        collision_meshes = _simplify_convex_components(
            source_meshes,
            target_faces=target.collision_target_faces,
            min_component_faces=max(20, target.min_component_faces),
        )
    else:
        raise ValueError(f"unsupported collision strategy {target.collision_strategy!r}")
    _write_collision_obj(destination, collision_meshes)
    if not collision_meshes:
        raise RuntimeError(f"no collision geometry found in {source}")
    output_scene = trimesh.load(destination, force="scene", process=False, split_objects=True)
    output_bounds = np.asarray(output_scene.bounds, dtype=np.float64)
    source_bounds = np.asarray(scene.bounds, dtype=np.float64)
    bound_error = float(np.max(np.abs(output_bounds - source_bounds)))
    if bound_error > target.max_bound_error_m:
        raise RuntimeError(
            f"collision bound error {bound_error:.9f} m exceeds "
            f"{target.max_bound_error_m:.9f} m for {source}"
        )
    actual_faces = int(sum(len(mesh.faces) for mesh in collision_meshes))
    if actual_faces > int(target.collision_target_faces * 1.02):
        raise RuntimeError(
            f"collision face count {actual_faces} exceeds 102% of target "
            f"{target.collision_target_faces} for {source}"
        )
    return {
        "source": str(source),
        "source_sha256": _sha256(source),
        "source_faces": int(sum(len(mesh.faces) for mesh in source_meshes)),
        "source_objects": len(source_meshes),
        "output": str(destination),
        "output_sha256": _sha256(destination),
        "output_objects": len(collision_meshes),
        "output_faces": actual_faces,
        "target_faces": target.collision_target_faces,
        "max_bound_error_m": bound_error,
        "max_allowed_bound_error_m": target.max_bound_error_m,
        "strategy": target.collision_strategy,
        "generator_revision": GEOMETRY_LOD_REVISION,
    }


def _build_mesh(
    source: Path,
    destination: Path,
    target: LodTarget,
) -> dict[str, object]:
    scene = cast(Any, trimesh.load(
        source,
        force="scene",
        process=False,
        split_objects=True,
        group_material=False,
    ))
    meshes = list(scene.dump())
    if not meshes:
        raise RuntimeError(f"no geometry found in {source}")
    original_bounds = np.asarray(scene.bounds, dtype=np.float64)
    if target.strategy != "quadric_edge_collapse":
        raise ValueError(f"unsupported LOD strategy {target.strategy!r}")
    simplified = _decimate_meshes(
        meshes,
        target_faces=target.target_faces,
        min_component_faces=target.min_component_faces,
    )

    if any(len(result.faces) == 0 or not np.isfinite(result.vertices).all() for result in simplified):
        raise RuntimeError(f"simplification produced invalid geometry for {source}")

    material_destination = destination.with_suffix(".mtl")
    material_source = source.with_suffix(".mtl")
    if not material_source.is_file():
        raise FileNotFoundError(material_source)
    _copy_file(material_source, material_destination)
    _write_obj(destination, simplified, material_destination.name)

    output_scene = trimesh.load(destination, force="scene", process=False)
    output_bounds = np.asarray(output_scene.bounds, dtype=np.float64)
    bound_error = float(np.max(np.abs(output_bounds - original_bounds)))
    if bound_error > target.max_bound_error_m:
        raise RuntimeError(
            f"LOD bound error {bound_error:.6f} m exceeds "
            f"{target.max_bound_error_m:.6f} m for {source}"
        )
    actual_faces = int(sum(len(mesh.faces) for mesh in simplified))
    if actual_faces > int(target.target_faces * 1.02):
        raise RuntimeError(
            f"LOD face count {actual_faces} exceeds 102% of target {target.target_faces} for {source}"
        )
    return {
        "source": str(source),
        "source_sha256": _sha256(source),
        "source_faces": int(sum(len(mesh.faces) for mesh in meshes)),
        "source_objects": len(meshes),
        "output": str(destination),
        "output_sha256": _sha256(destination),
        "output_faces": actual_faces,
        "target_faces": target.target_faces,
        "strategy": target.strategy,
        "generator_revision": GEOMETRY_LOD_REVISION,
        "materials": sorted(
            {
                str(getattr(getattr(mesh.visual, "material", None), "name", None) or "default")
                for mesh in simplified
            }
        ),
        "max_bound_error_m": bound_error,
        "max_allowed_bound_error_m": target.max_bound_error_m,
    }


def _rewrite_urdf(source: Path, destination: Path) -> None:
    tree = ET.parse(source)
    root = tree.getroot()
    visual_names = {target.relative_source.name: target.relative_output.name for target in LOD_TARGETS}
    collision_names = {
        target.relative_source.name: target.relative_collision.name for target in LOD_TARGETS
    }
    visual_rewrites = 0
    collision_rewrites = 0
    for link in root.findall("link"):
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is not None and Path(mesh.attrib["filename"]).name in visual_names:
                original = Path(mesh.attrib["filename"])
                mesh.set("filename", str(original.with_name(visual_names[original.name])).replace("\\", "/"))
                visual_rewrites += 1
        for collision in link.findall("collision"):
            mesh = collision.find("geometry/mesh")
            if mesh is not None and Path(mesh.attrib["filename"]).name in collision_names:
                original = Path(mesh.attrib["filename"])
                collision_path = original.with_name(collision_names[original.name])
                mesh.set("filename", str(collision_path).replace("\\", "/"))
                collision_rewrites += 1
    if visual_rewrites != len(LOD_TARGETS) or collision_rewrites != len(LOD_TARGETS):
        raise RuntimeError(
            f"expected {len(LOD_TARGETS)} visual/collision rewrites, got "
            f"{visual_rewrites}/{collision_rewrites}"
        )
    for link_name, specification in ADAPTER_SPECS.items():
        parent_link = root.find(f"link[@name='{link_name}']")
        if parent_link is None:
            raise RuntimeError(f"missing fingertip adapter parent link {link_name}")
        origin = tuple(float(value) for value in specification["origin"])
        adapter_visual_names = [str(specification["visual"])]
        if "support_visual" in specification:
            adapter_visual_names.append(str(specification["support_visual"]))
        for visual_name in adapter_visual_names:
            is_support = visual_name != "compact"
            visual = ET.SubElement(
                parent_link,
                "visual",
                {"name": "fingertip_support" if is_support else "fingertip_pad"},
            )
            ET.SubElement(
                visual,
                "origin",
                {"xyz": " ".join(f"{value:.6f}" for value in origin), "rpy": "0 0 0"},
            )
            geometry = ET.SubElement(visual, "geometry")
            ET.SubElement(
                geometry,
                "mesh",
                {"filename": f"../{ADAPTER_VISUALS[visual_name].as_posix()}"},
            )
            material = ET.SubElement(
                visual,
                "material",
                {"name": "adapter_aluminum" if is_support else "adapter_charcoal"},
            )
            ET.SubElement(
                material,
                "color",
                {"rgba": "0.46 0.50 0.52 1.0" if is_support else "0.055 0.070 0.075 1.0"},
            )
        for index, part in enumerate(specification["collision_parts"]):
            cx, cy, cz, hx, hy, hz = (float(value) for value in part)
            collision = ET.SubElement(
                parent_link,
                "collision",
                {"name": f"fingertip_adapter_{index:02d}"},
            )
            ET.SubElement(
                collision,
                "origin",
                {
                    "xyz": " ".join(
                        f"{value:.6f}"
                        for value in (origin[0] + cx, origin[1] + cy, origin[2] + cz)
                    ),
                    "rpy": "0 0 0",
                },
            )
            geometry = ET.SubElement(collision, "geometry")
            ET.SubElement(
                geometry,
                "box",
                {"size": " ".join(f"{2.0 * value:.6f}" for value in (hx, hy, hz))},
            )
    ET.indent(tree, space="  ")
    payload = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    _atomic_bytes(destination, payload)


def _without_geometry(tree_root: ET.Element) -> ET.Element:
    result = copy.deepcopy(tree_root)
    for link in result.findall("link"):
        for tag in ("visual", "collision"):
            for element in list(link.findall(tag)):
                link.remove(element)
    for element in result.iter():
        if element.text is not None and not element.text.strip():
            element.text = None
        if element.tail is not None and not element.tail.strip():
            element.tail = None
    return result


def _verify_kinematic_identity(source: Path, output: Path) -> None:
    source_root = _without_geometry(ET.parse(source).getroot())
    output_root = _without_geometry(ET.parse(output).getroot())
    if ET.tostring(source_root) != ET.tostring(output_root):
        raise RuntimeError("LOD URDF changed non-visual/non-collision robot structure")


def _reuse_mesh_entry(
    previous_entries: list[dict[str, object]],
    *,
    source: Path,
    destination: Path,
    target: LodTarget,
) -> dict[str, object] | None:
    source_sha256 = _sha256(source)
    expected_suffix = target.relative_output.as_posix()
    for candidate in previous_entries:
        if not str(candidate.get("output", "")).replace("\\", "/").endswith(expected_suffix):
            continue
        if candidate.get("source_sha256") != source_sha256:
            continue
        if _as_int(candidate.get("target_faces", 0)) != target.target_faces:
            continue
        if candidate.get("strategy") != target.strategy:
            continue
        if _as_int(candidate.get("generator_revision", 0)) != GEOMETRY_LOD_REVISION:
            continue
        if _as_int(candidate.get("output_faces", 0)) > int(target.target_faces * 1.02):
            continue
        if _as_float(candidate.get("max_bound_error_m", float("inf"))) > target.max_bound_error_m:
            continue
        if not destination.is_file() or not destination.with_suffix(".mtl").is_file():
            continue
        if _sha256(destination) != candidate.get("output_sha256"):
            continue
        reused = dict(candidate)
        reused.update(
            {
                "source": target.relative_source.as_posix(),
                "output": target.relative_output.as_posix(),
                "max_allowed_bound_error_m": target.max_bound_error_m,
            }
        )
        return reused
    return None


def _reuse_collision_entry(
    previous_entries: list[dict[str, object]],
    *,
    source: Path,
    destination: Path,
    target: LodTarget,
) -> dict[str, object] | None:
    source_sha256 = _sha256(source)
    expected_suffix = target.relative_collision.as_posix()
    for candidate in previous_entries:
        if not str(candidate.get("output", "")).replace("\\", "/").endswith(expected_suffix):
            continue
        if candidate.get("source_sha256") != source_sha256:
            continue
        if _as_int(candidate.get("target_faces", 0)) != target.collision_target_faces:
            continue
        if candidate.get("strategy") != target.collision_strategy:
            continue
        if _as_int(candidate.get("generator_revision", 0)) != GEOMETRY_LOD_REVISION:
            continue
        if _as_int(candidate.get("output_faces", 0)) > int(target.collision_target_faces * 1.02):
            continue
        if _as_float(candidate.get("max_bound_error_m", float("inf"))) > target.max_bound_error_m:
            continue
        if not destination.is_file() or _sha256(destination) != candidate.get("output_sha256"):
            continue
        reused = dict(candidate)
        reused.update(
            {
                "source": target.relative_source.as_posix(),
                "output": target.relative_collision.as_posix(),
                "max_allowed_bound_error_m": target.max_bound_error_m,
            }
        )
        return reused
    return None


def build(source_root: Path, output_root: Path) -> dict[str, object]:
    source_root = source_root.resolve()
    output_root = output_root.resolve()
    source_manifest_path = source_root / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("schema") != SOURCE_SCHEMA:
        raise RuntimeError(f"unexpected source manifest schema: {source_manifest.get('schema')!r}")
    source_urdf = source_root / URDF_RELATIVE_PATH
    if _sha256(source_urdf) != SOURCE_URDF_SHA256:
        raise RuntimeError("source URDF does not match the frozen R1/UMI3 asset")

    previous_entries: list[dict[str, object]] = []
    previous_collision_entries: list[dict[str, object]] = []
    previous_manifest_path = output_root / "manifest.json"
    if previous_manifest_path.is_file():
        try:
            previous_manifest = json.loads(previous_manifest_path.read_text(encoding="utf-8"))
            entries = previous_manifest.get("visual_lod", {}).get("meshes", [])
            if isinstance(entries, list):
                previous_entries = [entry for entry in entries if isinstance(entry, dict)]
            collisions = previous_manifest.get("visual_lod", {}).get("collisions", [])
            if isinstance(collisions, list):
                previous_collision_entries = [
                    entry for entry in collisions if isinstance(entry, dict)
                ]
        except (json.JSONDecodeError, OSError):
            previous_entries = []

    for relative in (Path("meshes/flexiv"), Path("LICENSES"), Path("config")):
        source = source_root / relative
        destination = output_root / relative
        shutil.copytree(source, destination, dirs_exist_ok=True)

    mesh_results = []
    collision_results = []
    for target in LOD_TARGETS:
        source = source_root / target.relative_source
        destination = output_root / target.relative_output
        result = _reuse_mesh_entry(
            previous_entries,
            source=source,
            destination=destination,
            target=target,
        )
        if result is None:
            result = _build_mesh(source, destination, target)
            result["source"] = target.relative_source.as_posix()
            result["output"] = target.relative_output.as_posix()
        mesh_results.append(result)
        collision_destination = output_root / target.relative_collision
        collision = _reuse_collision_entry(
            previous_collision_entries,
            source=source,
            destination=collision_destination,
            target=target,
        )
        if collision is None:
            collision = _build_collision_mesh(source, collision_destination, target)
            collision["source"] = target.relative_source.as_posix()
            collision["output"] = target.relative_collision.as_posix()
        collision_results.append(collision)
        obsolete_proxy = output_root / target.relative_source.with_name(
            target.relative_source.name + ".convex.stl"
        )
        obsolete_proxy.unlink(missing_ok=True)

    output_urdf = output_root / URDF_RELATIVE_PATH
    _rewrite_urdf(source_urdf, output_urdf)
    _verify_kinematic_identity(source_urdf, output_urdf)
    output_urdf_sha256 = _sha256(output_urdf)
    adapter_visuals = _build_adapter_visuals(output_root)

    manifest: dict[str, Any] = {
        key: value
        for key, value in source_manifest.items()
        if key not in {"files", "schema", "urdf", "urdf_sha256"}
    }
    manifest.update(
        {
            "schema": LOD_SCHEMA,
            "asset_variant": "visual_lod_v1",
            "source_manifest_schema": SOURCE_SCHEMA,
            "source_manifest_sha256": _sha256(source_manifest_path),
            "source_urdf_sha256": SOURCE_URDF_SHA256,
            "urdf": str(URDF_RELATIVE_PATH),
            "urdf_sha256": output_urdf_sha256,
            "visual_lod": {
                "generator": "alpha_gym.asset_pipeline.flexiv_lod",
                "visual_meshes_only": False,
                "geometry_lod_revision": GEOMETRY_LOD_REVISION,
                "kinematics_identical_to_source": True,
                "collision_meshes": "separate_per_link",
                "fingertip_adapters_embedded_in_urdf": True,
                "fingertip_adapter_body_count": 0,
                "fingertip_adapter_constraint_count": 0,
                "meshes": mesh_results,
                "collisions": collision_results,
                "fingertip_adapter_visuals": adapter_visuals,
            },
            "files": _file_inventory(output_root),
        }
    )
    _atomic_bytes(
        output_root / "manifest.json",
        (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="audited R1/UMI3 source bundle (no personal path default)",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    manifest: dict[str, Any] = build(args.source_root, args.output_root)
    summary = {
        "output_root": str(args.output_root.resolve()),
        "urdf_sha256": manifest["urdf_sha256"],
        "meshes": [
            {
                "output": entry["output"],
                "source_faces": entry["source_faces"],
                "output_faces": entry["output_faces"],
                "max_bound_error_m": entry["max_bound_error_m"],
            }
            for entry in manifest["visual_lod"]["meshes"]
        ],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
