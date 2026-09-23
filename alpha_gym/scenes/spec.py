"""SceneSpec — the unified, sim-agnostic env/robot description.

One YAML document (or in-memory `SceneSpec`) describes a complete scene:
workspace (table/ground), robots (by embodiment reference — the robot LEAF
format stays standard URDF), entities (primitives / meshes / URDF
articulations / non-colliding sites), cameras, and the TASK BINDINGS that
make evaluation sim-agnostic:

- ``task.success`` names a predicate in
  ``alpha_gym.benchmarks.success_registry`` (+ extras thresholds);
- ``task.projection`` declares how predicate keys are computed from NAMED
  scene entities (positions, joint qpos, pairwise distances, rotation
  errors). The middleware evaluates these through the uniform state API on
  ANY backend — no per-simulator projector code per task.

Per-episode randomization is part of the spec (``spawn`` blocks) and is
sampled by `sample_spawns` with a seeded RNG in the MIDDLEWARE, so every
simulator receives the same concrete poses for the same seed.

Conventions:
- quaternions are **wxyz** everywhere in specs and middleware (PyBullet's
  xyzw is converted at that interpreter's boundary);
- the world frame has the robot base at the origin and the table SURFACE at
  z=0 (the mplib planning layer assumes base-at-origin);
- entity/robot names are unique within a scene and are the handles of the
  middleware state API.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

LIBRARY_DIR = Path(__file__).parent / "library"

IDENTITY_POSE = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)  # x y z qw qx qy qz

# Default owned table: a static box whose TOP surface is at z=0, in front of
# the robot base (which sits at the origin on the same surface).
DEFAULT_TABLE = {
    "half_size": (0.5, 0.6, 0.025),
    "center": (0.25, 0.0, -0.025),  # top at z=0
    "color": (0.6, 0.45, 0.3),
}
DEFAULT_GROUND_Z = -0.75

ENTITY_TYPES = ("box", "sphere", "cylinder", "mesh", "urdf", "site")
BODY_TYPES = ("static", "kinematic", "dynamic")


class SceneSpecLoadError(ValueError):
    """Raised when a serialized scene cannot be decoded or validated."""


class SpawnSamplingError(ValueError):
    """Raised when a valid concrete placement cannot be sampled."""


# ─────────────────────────────────────────────────────────────────────
# Quaternion utilities (wxyz canonical)
# ─────────────────────────────────────────────────────────────────────


def quat_wxyz_to_xyzw(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    return np.array([q[1], q[2], q[3], q[0]])


def quat_xyzw_to_wxyz(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    return np.array([q[3], q[0], q[1], q[2]])


def yaw_to_quat_wxyz(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def quat_mul_wxyz(a, b) -> np.ndarray:
    aw, ax, ay, az = np.asarray(a, dtype=np.float64).reshape(4)
    bw, bx, by, bz = np.asarray(b, dtype=np.float64).reshape(4)
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def canonicalize_quat_wxyz(q) -> np.ndarray:
    """Map to the qw ≥ 0 hemisphere (q and −q are the same rotation).

    PyBullet returns canonical-hemisphere quaternions while SAPIEN returns
    them as set — canonicalizing at every middleware boundary makes poses
    component-wise comparable across simulators.
    """
    q = np.asarray(q, dtype=np.float64).reshape(4)
    if not np.isfinite(q).all():
        raise ValueError("quaternion must contain finite values")
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        raise ValueError("quaternion norm must be non-zero")
    q = q / norm
    return -q if q[0] < 0 else q


def canonicalize_pose_wxyz(pose7) -> np.ndarray:
    pose = np.asarray(pose7, dtype=np.float64).reshape(7).copy()
    pose[3:] = canonicalize_quat_wxyz(pose[3:])
    return pose


def quat_geodesic_angle_wxyz(a, b) -> float:
    """Rotation angle (rad) between two wxyz quaternions."""
    a = np.asarray(a, dtype=np.float64).reshape(4)
    b = np.asarray(b, dtype=np.float64).reshape(4)
    dot = abs(float(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b))))
    return 2.0 * math.acos(min(1.0, dot))


def random_quat_wxyz(rng: np.random.Generator) -> np.ndarray:
    """Uniform random rotation (Shoemake)."""
    u1, u2, u3 = rng.uniform(size=3)
    return np.array(
        [
            math.sqrt(u1) * math.cos(2 * math.pi * u3),
            math.sqrt(1 - u1) * math.sin(2 * math.pi * u2),
            math.sqrt(1 - u1) * math.cos(2 * math.pi * u2),
            math.sqrt(u1) * math.sin(2 * math.pi * u3),
        ]
    )


# ─────────────────────────────────────────────────────────────────────
# Spec dataclasses
# ─────────────────────────────────────────────────────────────────────


@dataclass
class SpawnSpec:
    """Per-episode placement: a fixed pose or a seeded distribution."""

    pose: list | None = None  # fixed 7D wxyz — overrides everything
    xy_uniform: list | None = None  # [[xmin, ymin], [xmax, ymax]]
    z: float | None = None  # fixed height of the entity ORIGIN
    z_uniform: list | None = None  # [zmin, zmax]
    yaw_uniform: bool = False  # random rotation about world z
    quat_uniform: bool = False  # fully random orientation (in-hand goals)
    qpos_init: str | list | None = None  # articulations: "zeros" | "lower" | explicit
    min_separation: float = 0.0  # rejection-sampling distance to other sampled entities

    def __post_init__(self) -> None:
        if self.pose is not None:
            pose = np.asarray(self.pose, dtype=np.float64)
            if pose.shape != (7,) or not np.isfinite(pose).all():
                raise ValueError("spawn pose must be a finite 7D wxyz pose")
            pose[3:] = canonicalize_quat_wxyz(pose[3:])
            self.pose = pose.tolist()
        if self.xy_uniform is not None:
            bounds = np.asarray(self.xy_uniform, dtype=np.float64)
            if bounds.shape != (2, 2) or not np.isfinite(bounds).all():
                raise ValueError("spawn xy_uniform must be finite [[xmin,ymin],[xmax,ymax]]")
            if np.any(bounds[1] < bounds[0]):
                raise ValueError("spawn xy_uniform upper bounds must be >= lower bounds")
        if self.z_uniform is not None:
            bounds = np.asarray(self.z_uniform, dtype=np.float64)
            if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[1] < bounds[0]:
                raise ValueError("spawn z_uniform must be finite [zmin,zmax] with zmax >= zmin")
        if self.yaw_uniform and self.quat_uniform:
            raise ValueError("spawn cannot request both yaw_uniform and quat_uniform")
        if not np.isfinite(float(self.min_separation)) or self.min_separation < 0:
            raise ValueError("spawn min_separation must be finite and non-negative")

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v not in (None, False, 0.0)}


@dataclass
class RobotSpec:
    name: str
    embodiment: str  # key into simulations.embodiments.REGISTRY
    base_pose: list = field(default_factory=lambda: list(IDENTITY_POSE))
    initial_qpos: str | list = "default"  # "default" → embodiment.initial_qpos
    controller: str | None = None  # versioned runtime controller contract
    collision_profile: str | None = None
    home_qpos: list | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.embodiment:
            raise ValueError("robot name and embodiment must be non-empty")
        pose = np.asarray(self.base_pose, dtype=np.float64)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError(f"robot {self.name!r}: base_pose must be a finite 7D pose")
        pose[3:] = canonicalize_quat_wxyz(pose[3:])
        self.base_pose = pose.tolist()
        for field_name in ("initial_qpos", "home_qpos"):
            value = getattr(self, field_name)
            if isinstance(value, list):
                array = np.asarray(value, dtype=np.float64)
                if array.ndim != 1 or not np.isfinite(array).all():
                    raise ValueError(f"robot {self.name!r}: {field_name} must be a finite vector")


@dataclass
class EntitySpec:
    name: str
    type: str  # box|sphere|cylinder|mesh|urdf|site
    body: str = "dynamic"  # static|kinematic|dynamic (site is always non-colliding)
    # geometry (per type)
    half_size: float | list | None = None  # box (scalar or [x,y,z]); site marker size
    radius: float | None = None  # sphere/cylinder/site
    half_length: float | None = None  # cylinder
    uri: str | None = None  # mesh/urdf — assets registry URI or path
    collision_uri: str | None = None  # mesh: separate collision file (default: uri)
    scale: float = 1.0
    fix_root: bool = True  # urdf articulations
    color: list = field(default_factory=lambda: [0.7, 0.7, 0.7])
    opacity: float = 1.0
    mass: float | None = None  # None → interpreter/density default
    lateral_friction: float | None = None
    spinning_friction: float | None = None
    rolling_friction: float | None = None
    restitution: float | None = None
    linear_damping: float | None = None
    angular_damping: float | None = None
    spawn: SpawnSpec = field(default_factory=SpawnSpec)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("entity name must be non-empty")
        if self.type not in ENTITY_TYPES:
            raise ValueError(f"entity {self.name!r}: unknown type {self.type!r} (∈ {ENTITY_TYPES})")
        if self.body not in BODY_TYPES:
            raise ValueError(f"entity {self.name!r}: unknown body {self.body!r} (∈ {BODY_TYPES})")
        if self.type in ("mesh", "urdf") and not self.uri:
            raise ValueError(f"entity {self.name!r}: type {self.type!r} requires uri")
        color = np.asarray(self.color, dtype=np.float64)
        if color.shape != (3,) or not np.isfinite(color).all() or np.any((color < 0) | (color > 1)):
            raise ValueError(f"entity {self.name!r}: color must contain three values in [0, 1]")
        if not np.isfinite(float(self.opacity)) or not 0.0 <= self.opacity <= 1.0:
            raise ValueError(f"entity {self.name!r}: opacity must be in [0, 1]")
        if not np.isfinite(float(self.scale)) or self.scale <= 0:
            raise ValueError(f"entity {self.name!r}: scale must be positive")
        for field_name in ("radius", "half_length", "mass"):
            value = getattr(self, field_name)
            if value is not None and (not np.isfinite(float(value)) or float(value) <= 0):
                raise ValueError(f"entity {self.name!r}: {field_name} must be positive")
        for field_name in (
            "lateral_friction",
            "spinning_friction",
            "rolling_friction",
            "restitution",
            "linear_damping",
            "angular_damping",
        ):
            value = getattr(self, field_name)
            if value is not None and (not np.isfinite(float(value)) or float(value) < 0):
                raise ValueError(f"entity {self.name!r}: {field_name} must be non-negative")
        if self.type in {"box", "site"} and self.half_size is not None:
            _ = self.box_half_sizes()

    def box_half_sizes(self) -> np.ndarray:
        hs = self.half_size if self.half_size is not None else 0.02
        arr = np.asarray(hs, dtype=np.float64).reshape(-1)
        arr = np.repeat(arr, 3) if arr.size == 1 else arr
        if arr.shape != (3,) or not np.isfinite(arr).all() or np.any(arr <= 0):
            raise ValueError(f"entity {self.name!r}: half_size must be one or three positive values")
        return arr


@dataclass
class SceneCameraSpec:
    name: str
    width: int = 640
    height: int = 480
    fov: float = 1.2  # vertical, radians
    eye: list = field(default_factory=lambda: [0.6, 0.7, 0.6])
    target: list = field(default_factory=lambda: [0.1, 0.0, 0.1])
    near: float = 0.01
    far: float = 100.0
    parent_robot: str | None = None
    parent_link: str | None = None
    mount_pose: list | None = None  # T_link_camera, xyz + wxyz
    projection_model: str = "pinhole"  # pinhole | equidistant_fisheye

    def __post_init__(self) -> None:
        if not self.name or self.width <= 0 or self.height <= 0:
            raise ValueError("camera name and positive width/height are required")
        if (self.parent_robot is None) != (self.parent_link is None):
            raise ValueError("link-mounted camera requires both parent_robot and parent_link")
        if self.parent_robot is not None:
            if self.mount_pose is None or len(self.mount_pose) != 7:
                raise ValueError("link-mounted camera requires a 7D wxyz mount_pose")
        elif self.mount_pose is not None:
            raise ValueError("world camera cannot declare mount_pose without a parent link")
        if self.fov <= 0 or self.near <= 0 or self.far <= self.near:
            raise ValueError("camera fov/near/far must satisfy fov > 0 and 0 < near < far")
        if self.projection_model not in {"pinhole", "equidistant_fisheye"}:
            raise ValueError("camera projection_model must be 'pinhole' or 'equidistant_fisheye'")
        if self.parent_robot is None:
            eye = np.asarray(self.eye, dtype=np.float64)
            target = np.asarray(self.target, dtype=np.float64)
            if (
                eye.shape != (3,)
                or target.shape != (3,)
                or not np.isfinite(eye).all()
                or not np.isfinite(target).all()
            ):
                raise ValueError("world camera eye/target must be finite 3D vectors")
            if np.allclose(eye, target):
                raise ValueError("world camera eye and target must differ")


@dataclass
class ProjectionBinding:
    """How ONE predicate key is computed from named scene state.

    Exactly one of the following forms:
    - entity + attr:  attr ∈ {pos (3,), pos.xy, pos.z, pose (7 wxyz),
                              joint_qpos [joint], joint_open_frac [joint]}
    - distance: [a, b]           → ‖pos(a) − pos(b)‖
    - rot_error: [obj, goal]     → geodesic angle between orientations (rad)
    """

    entity: str | None = None
    attr: str | None = None
    joint: str | None = None
    distance: list | None = None
    rot_error: list | None = None

    _ATTRS = ("pos", "pos.xy", "pos.z", "pose", "joint_qpos", "joint_open_frac")

    def __post_init__(self) -> None:
        forms = [self.entity is not None, self.distance is not None, self.rot_error is not None]
        if sum(forms) != 1:
            raise ValueError(f"projection binding must use exactly one form, got {self}")
        if self.entity is not None:
            if self.attr not in self._ATTRS:
                raise ValueError(f"projection attr {self.attr!r} not in {self._ATTRS}")
        if self.distance is not None and len(self.distance) != 2:
            raise ValueError("projection distance must reference exactly two entities")
        if self.rot_error is not None and len(self.rot_error) != 2:
            raise ValueError("projection rot_error must reference exactly two entities")


@dataclass
class SuccessBinding:
    name: str
    extras: dict = field(default_factory=dict)


@dataclass
class TaskBinding:
    success: SuccessBinding | None = None
    projection: dict = field(default_factory=dict)  # key -> ProjectionBinding


@dataclass
class WorkspaceSpec:
    table: bool = True
    ground: bool = True
    ground_z: float = DEFAULT_GROUND_Z  # trifinger-style arenas use 0.0
    table_half_extents: list = field(default_factory=lambda: list(DEFAULT_TABLE["half_size"]))
    table_center: list = field(default_factory=lambda: list(DEFAULT_TABLE["center"]))
    table_color: list = field(default_factory=lambda: list(DEFAULT_TABLE["color"]))
    table_lateral_friction: float = 0.9
    safety_bounds: list | None = None

    def __post_init__(self) -> None:
        half_extents = np.asarray(self.table_half_extents, dtype=np.float64)
        center = np.asarray(self.table_center, dtype=np.float64)
        color = np.asarray(self.table_color, dtype=np.float64)
        if half_extents.shape != (3,) or np.any(half_extents <= 0) or not np.isfinite(half_extents).all():
            raise ValueError("workspace table_half_extents must be three positive finite values")
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("workspace table_center must be a finite 3D vector")
        if color.shape != (3,) or not np.isfinite(color).all() or np.any((color < 0) | (color > 1)):
            raise ValueError("workspace table_color must contain three values in [0, 1]")
        if not np.isfinite(float(self.table_lateral_friction)) or self.table_lateral_friction < 0:
            raise ValueError("workspace table_lateral_friction must be non-negative")
        if self.safety_bounds is not None:
            bounds = np.asarray(self.safety_bounds, dtype=np.float64)
            if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
                raise ValueError("workspace safety_bounds must be finite [[min3],[max3]]")


@dataclass
class SceneSpec:
    """The unified scene description. See module docstring."""

    name: str
    schema_version: int = 1
    workspace: WorkspaceSpec = field(default_factory=WorkspaceSpec)
    robots: list = field(default_factory=list)  # [RobotSpec]
    entities: list = field(default_factory=list)  # [EntitySpec]
    cameras: list = field(default_factory=list)  # [SceneCameraSpec]
    lights: str = "default"
    task: TaskBinding = field(default_factory=TaskBinding)

    # ── validation ────────────────────────────────────────────────────

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("scene name must be non-empty")
        if self.schema_version not in {1, 2}:
            raise ValueError(f"unsupported SceneSpec schema_version {self.schema_version}")
        names = [r.name for r in self.robots] + [e.name for e in self.entities]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"scene {self.name!r}: duplicate entity/robot names {sorted(dupes)}")
        camera_names = [camera.name for camera in self.cameras]
        camera_dupes = {name for name in camera_names if camera_names.count(name) > 1}
        if camera_dupes:
            raise ValueError(f"scene {self.name!r}: duplicate camera names {sorted(camera_dupes)}")
        known = set(names)
        for key, binding in self.task.projection.items():
            refs = (
                ([binding.entity] if binding.entity else [])
                + list(binding.distance or [])
                + list(binding.rot_error or [])
            )
            for ref in refs:
                if ref not in known:
                    raise ValueError(
                        f"scene {self.name!r}: projection {key!r} references unknown "
                        f"entity {ref!r} (known: {sorted(known)})"
                    )
        robot_names = {robot.name for robot in self.robots}
        for camera in self.cameras:
            if camera.parent_robot is not None and camera.parent_robot not in robot_names:
                raise ValueError(
                    f"scene {self.name!r}: camera {camera.name!r} references unknown robot "
                    f"{camera.parent_robot!r}"
                )

    def entity(self, name: str) -> EntitySpec:
        for e in self.entities:
            if e.name == name:
                return e
        raise KeyError(f"scene {self.name!r} has no entity {name!r}")

    # ── (de)serialization ─────────────────────────────────────────────

    def to_dict(self) -> dict:
        d = {
            "name": self.name,
            "schema_version": self.schema_version,
            "workspace": asdict(self.workspace),
            "robots": [asdict(r) for r in self.robots],
            "entities": [
                {
                    **{k: v for k, v in asdict(e).items() if k != "spawn" and v is not None},
                    "spawn": e.spawn.to_dict(),
                }
                for e in self.entities
            ],
            "cameras": [asdict(c) for c in self.cameras],
            "lights": self.lights,
        }
        if self.task.success or self.task.projection:
            task: dict[str, Any] = {}
            if self.task.success:
                task["success"] = asdict(self.task.success)
            if self.task.projection:
                task["projection"] = {
                    k: {kk: vv for kk, vv in asdict(b).items() if vv is not None}
                    for k, b in self.task.projection.items()
                }
            d["task"] = task
        return d

    @classmethod
    def from_dict(cls, d: dict) -> SceneSpec:
        if not isinstance(d, dict):
            raise SceneSpecLoadError(
                f"SceneSpec document must be a mapping, got {type(d).__name__}"
            )
        if "name" not in d:
            raise SceneSpecLoadError("SceneSpec document is missing required key 'name'")
        task_d = d.get("task", {}) or {}
        try:
            return cls(
                name=d["name"],
                schema_version=int(d.get("schema_version", 1)),
                workspace=WorkspaceSpec(**(d.get("workspace") or {})),
                robots=[RobotSpec(**r) for r in d.get("robots", [])],
                entities=[
                    EntitySpec(
                        **{
                            **{k: v for k, v in e.items() if k != "spawn"},
                            "spawn": SpawnSpec(**(e.get("spawn") or {})),
                        }
                    )
                    for e in d.get("entities", [])
                ],
                cameras=[SceneCameraSpec(**c) for c in d.get("cameras", [])],
                lights=d.get("lights", "default"),
                task=TaskBinding(
                    success=(
                        SuccessBinding(**task_d["success"])
                        if "success" in task_d
                        else None
                    ),
                    projection={
                        k: ProjectionBinding(**b)
                        for k, b in (task_d.get("projection") or {}).items()
                    },
                ),
            )
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, SceneSpecLoadError):
                raise
            raise SceneSpecLoadError(f"invalid SceneSpec {d.get('name')!r}: {exc}") from exc

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))
        return path

    @classmethod
    def load(cls, path: str | Path) -> SceneSpec:
        path = Path(path)
        try:
            document = yaml.safe_load(path.read_text())
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise SceneSpecLoadError(f"could not load SceneSpec from {path}: {exc}") from exc
        try:
            return cls.from_dict(document)
        except SceneSpecLoadError as exc:
            raise SceneSpecLoadError(f"{path}: {exc}") from exc

    @classmethod
    def from_library(cls, name: str) -> SceneSpec:
        path = LIBRARY_DIR / f"{name}.yaml"
        if not path.exists():
            available = sorted(p.stem for p in LIBRARY_DIR.glob("*.yaml"))
            raise FileNotFoundError(f"no scene {name!r} in {LIBRARY_DIR} (available: {available})")
        return cls.load(path)


def list_library_scenes() -> list:
    if not LIBRARY_DIR.exists():
        return []
    return sorted(p.stem for p in LIBRARY_DIR.glob("*.yaml"))


# ─────────────────────────────────────────────────────────────────────
# Seeded spawn sampling (shared by every simulator)
# ─────────────────────────────────────────────────────────────────────


def sample_spawns(spec: SceneSpec, rng: np.random.Generator) -> dict:
    """Sample concrete per-episode placements for every entity.

    Returns {entity_name: {"pose": (7,) wxyz ndarray, "qpos": ndarray|str|None}}.
    Sampling runs in the MIDDLEWARE with the episode seed and the SAME
    concrete numbers are handed to whichever interpreter is active, so a
    seed reproduces identical initial layouts on every simulator (physics
    settling afterwards may still differ — documented).
    """
    placements: dict[str, dict[str, Any]] = {}
    placed_xy: list[tuple[str, float, float, float]] = []  # (name, x, y, min_sep)

    # Reserve every fixed placement before sampling random entities so the
    # result is independent of declaration order.
    for entity in spec.entities:
        if entity.spawn.pose is None:
            continue
        pose = canonicalize_pose_wxyz(entity.spawn.pose)
        candidate = (entity.name, float(pose[0]), float(pose[1]), float(entity.spawn.min_separation))
        for other_name, px, py, psep in placed_xy:
            required = max(candidate[3], psep)
            if required > 0 and (candidate[1] - px) ** 2 + (candidate[2] - py) ** 2 < required**2:
                raise SpawnSamplingError(
                    f"fixed spawns {other_name!r}/{entity.name!r} violate min_separation={required}"
                )
        placed_xy.append(candidate)

    for e in spec.entities:
        s = e.spawn
        if s.pose is not None:
            pose = canonicalize_pose_wxyz(s.pose)
        else:
            # xy
            if s.xy_uniform is not None:
                lo, hi = np.asarray(s.xy_uniform[0]), np.asarray(s.xy_uniform[1])
                for _attempt in range(100):
                    xy = rng.uniform(lo, hi)
                    sep = float(s.min_separation)
                    if sep <= 0 or all(
                        (xy[0] - px) ** 2 + (xy[1] - py) ** 2 >= max(sep, psep) ** 2
                        for _name, px, py, psep in placed_xy
                    ):
                        break
                else:
                    raise SpawnSamplingError(
                        f"could not sample spawn for {e.name!r} satisfying min_separation "
                        "after 100 attempts"
                    )
                x, y = float(xy[0]), float(xy[1])
            else:
                x, y = 0.0, 0.0
                sep = float(s.min_separation)
                if sep > 0 and any(
                    (x - px) ** 2 + (y - py) ** 2 < max(sep, psep) ** 2
                    for _name, px, py, psep in placed_xy
                ):
                    raise SpawnSamplingError(
                        f"spawn for {e.name!r} violates min_separation"
                    )
            # z
            if s.z_uniform is not None:
                z = float(rng.uniform(s.z_uniform[0], s.z_uniform[1]))
            elif s.z is not None:
                z = float(s.z)
            else:
                z = 0.0
            # orientation
            if s.quat_uniform:
                quat = random_quat_wxyz(rng)
            elif s.yaw_uniform:
                quat = yaw_to_quat_wxyz(float(rng.uniform(0, 2 * math.pi)))
            else:
                quat = np.array([1.0, 0.0, 0.0, 0.0])
            pose = np.concatenate([[x, y, z], canonicalize_quat_wxyz(quat)])
        if s.pose is None:
            placed_xy.append(
                (e.name, float(pose[0]), float(pose[1]), float(s.min_separation))
            )

        qpos: Any = None
        if e.type == "urdf":
            qpos = s.qpos_init if s.qpos_init is not None else "zeros"
            if isinstance(qpos, list):
                qpos = np.asarray(qpos, dtype=np.float64)
        placements[e.name] = {"pose": pose, "qpos": qpos}
    return placements


__all__ = [
    "DEFAULT_GROUND_Z",
    "DEFAULT_TABLE",
    "ENTITY_TYPES",
    "IDENTITY_POSE",
    "EntitySpec",
    "ProjectionBinding",
    "RobotSpec",
    "SceneCameraSpec",
    "SceneSpec",
    "SceneSpecLoadError",
    "SpawnSpec",
    "SpawnSamplingError",
    "SuccessBinding",
    "TaskBinding",
    "WorkspaceSpec",
    "canonicalize_pose_wxyz",
    "canonicalize_quat_wxyz",
    "list_library_scenes",
    "quat_geodesic_angle_wxyz",
    "quat_mul_wxyz",
    "quat_wxyz_to_xyzw",
    "quat_xyzw_to_wxyz",
    "random_quat_wxyz",
    "sample_spawns",
    "yaw_to_quat_wxyz",
]
