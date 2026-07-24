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
    "center": (0.25, 0.0, -0.025),   # top at z=0
    "color": (0.6, 0.45, 0.3),
}
DEFAULT_GROUND_Z = -0.75

ENTITY_TYPES = ("box", "sphere", "cylinder", "mesh", "urdf", "site")
BODY_TYPES = ("static", "kinematic", "dynamic")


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
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def canonicalize_quat_wxyz(q) -> np.ndarray:
    """Map to the qw ≥ 0 hemisphere (q and −q are the same rotation).

    PyBullet returns canonical-hemisphere quaternions while SAPIEN returns
    them as set — canonicalizing at every middleware boundary makes poses
    component-wise comparable across simulators.
    """
    q = np.asarray(q, dtype=np.float64).reshape(4)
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
    return np.array([
        math.sqrt(u1) * math.cos(2 * math.pi * u3),
        math.sqrt(1 - u1) * math.sin(2 * math.pi * u2),
        math.sqrt(1 - u1) * math.cos(2 * math.pi * u2),
        math.sqrt(u1) * math.sin(2 * math.pi * u3),
    ])


# ─────────────────────────────────────────────────────────────────────
# Spec dataclasses
# ─────────────────────────────────────────────────────────────────────


@dataclass
class SpawnSpec:
    """Per-episode placement: a fixed pose or a seeded distribution."""

    pose: list | None = None                 # fixed 7D wxyz — overrides everything
    xy_uniform: list | None = None           # [[xmin, ymin], [xmax, ymax]]
    z: float | None = None                   # fixed height of the entity ORIGIN
    z_uniform: list | None = None            # [zmin, zmax]
    yaw_uniform: bool = False                # random rotation about world z
    quat_uniform: bool = False               # fully random orientation (in-hand goals)
    qpos_init: str | list | None = None      # articulations: "zeros" | "lower" | explicit
    min_separation: float = 0.0              # rejection-sampling distance to other sampled entities

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v not in (None, False, 0.0)}


@dataclass
class RobotSpec:
    name: str
    embodiment: str                          # key into simulations.embodiments.REGISTRY
    base_pose: list = field(default_factory=lambda: list(IDENTITY_POSE))
    initial_qpos: str | list = "default"     # "default" → embodiment.initial_qpos


@dataclass
class EntitySpec:
    name: str
    type: str                                # box|sphere|cylinder|mesh|urdf|site
    body: str = "dynamic"                    # static|kinematic|dynamic (site is always non-colliding)
    # geometry (per type)
    half_size: float | list | None = None    # box (scalar or [x,y,z]); site marker size
    radius: float | None = None              # sphere/cylinder/site
    half_length: float | None = None         # cylinder
    uri: str | None = None                   # mesh/urdf — assets registry URI or path
    collision_uri: str | None = None         # mesh: separate collision file (default: uri)
    scale: float = 1.0
    fix_root: bool = True                    # urdf articulations
    color: list = field(default_factory=lambda: [0.7, 0.7, 0.7])
    mass: float | None = None                # None → interpreter/density default
    spawn: SpawnSpec = field(default_factory=SpawnSpec)

    def __post_init__(self) -> None:
        if self.type not in ENTITY_TYPES:
            raise ValueError(f"entity {self.name!r}: unknown type {self.type!r} (∈ {ENTITY_TYPES})")
        if self.body not in BODY_TYPES:
            raise ValueError(f"entity {self.name!r}: unknown body {self.body!r} (∈ {BODY_TYPES})")
        if self.type in ("mesh", "urdf") and not self.uri:
            raise ValueError(f"entity {self.name!r}: type {self.type!r} requires uri")

    def box_half_sizes(self) -> np.ndarray:
        hs = self.half_size if self.half_size is not None else 0.02
        arr = np.asarray(hs, dtype=np.float64).reshape(-1)
        return np.repeat(arr, 3) if arr.size == 1 else arr


@dataclass
class SceneCameraSpec:
    name: str
    width: int = 640
    height: int = 480
    fov: float = 1.2                          # vertical, radians
    eye: list = field(default_factory=lambda: [0.6, 0.7, 0.6])
    target: list = field(default_factory=lambda: [0.1, 0.0, 0.1])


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


@dataclass
class SuccessBinding:
    name: str
    extras: dict = field(default_factory=dict)


@dataclass
class TaskBinding:
    success: SuccessBinding | None = None
    projection: dict = field(default_factory=dict)   # key -> ProjectionBinding


@dataclass
class WorkspaceSpec:
    table: bool = True
    ground: bool = True
    ground_z: float = DEFAULT_GROUND_Z   # trifinger-style arenas use 0.0


@dataclass
class SceneSpec:
    """The unified scene description. See module docstring."""

    name: str
    workspace: WorkspaceSpec = field(default_factory=WorkspaceSpec)
    robots: list = field(default_factory=list)       # [RobotSpec]
    entities: list = field(default_factory=list)     # [EntitySpec]
    cameras: list = field(default_factory=list)      # [SceneCameraSpec]
    lights: str = "default"
    task: TaskBinding = field(default_factory=TaskBinding)

    # ── validation ────────────────────────────────────────────────────

    def __post_init__(self) -> None:
        names = [r.name for r in self.robots] + [e.name for e in self.entities]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"scene {self.name!r}: duplicate entity/robot names {sorted(dupes)}")
        known = set(names)
        for key, binding in self.task.projection.items():
            refs = ([binding.entity] if binding.entity else []) + list(
                binding.distance or []) + list(binding.rot_error or [])
            for ref in refs:
                if ref not in known:
                    raise ValueError(
                        f"scene {self.name!r}: projection {key!r} references unknown "
                        f"entity {ref!r} (known: {sorted(known)})"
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
            "workspace": asdict(self.workspace),
            "robots": [asdict(r) for r in self.robots],
            "entities": [
                {**{k: v for k, v in asdict(e).items() if k != "spawn" and v is not None},
                 "spawn": e.spawn.to_dict()}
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
    def from_dict(cls, d: dict) -> "SceneSpec":
        task_d = d.get("task", {}) or {}
        return cls(
            name=d["name"],
            workspace=WorkspaceSpec(**(d.get("workspace") or {})),
            robots=[RobotSpec(**r) for r in d.get("robots", [])],
            entities=[
                EntitySpec(**{**{k: v for k, v in e.items() if k != "spawn"},
                              "spawn": SpawnSpec(**(e.get("spawn") or {}))})
                for e in d.get("entities", [])
            ],
            cameras=[SceneCameraSpec(**c) for c in d.get("cameras", [])],
            lights=d.get("lights", "default"),
            task=TaskBinding(
                success=SuccessBinding(**task_d["success"]) if "success" in task_d else None,
                projection={k: ProjectionBinding(**b)
                            for k, b in (task_d.get("projection") or {}).items()},
            ),
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "SceneSpec":
        return cls.from_dict(yaml.safe_load(Path(path).read_text()))

    @classmethod
    def from_library(cls, name: str) -> "SceneSpec":
        path = LIBRARY_DIR / f"{name}.yaml"
        if not path.exists():
            available = sorted(p.stem for p in LIBRARY_DIR.glob("*.yaml"))
            raise FileNotFoundError(
                f"no scene {name!r} in {LIBRARY_DIR} (available: {available})"
            )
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
    placed_xy: list[tuple[float, float, float]] = []  # (x, y, min_sep)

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
                        for px, py, psep in placed_xy
                    ):
                        break
                x, y = float(xy[0]), float(xy[1])
            else:
                x, y = 0.0, 0.0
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
        placed_xy.append((float(pose[0]), float(pose[1]), float(s.min_separation)))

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
    "SpawnSpec",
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
