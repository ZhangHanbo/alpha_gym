"""Deterministic causal tabletop scene shared by simulation and evaluation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from alpha_gym.scenes.spec import SceneSpec

NUM_OBJECTS = 9
COLOR_NAMES = ("red", "green", "blue")
COLOR_NAMES_ZH = ("红色", "绿色", "蓝色")
COLOR_RGBA = (
    (0.88, 0.16, 0.12, 1.0),
    (0.12, 0.72, 0.25, 1.0),
    (0.12, 0.32, 0.88, 1.0),
)
SOURCE_X = np.asarray((-0.39, 0.0, 0.39), dtype=np.float64)
SOURCE_Y = 0.24
SOURCE_HALF_WIDTH = 0.14
# Keep every source spawn inside at least one Panda's verified top-grasp
# workspace.  The previous 0.205 m half-height placed corner objects at
# |y|≈0.45 m where neither arm could close the final 15–20 mm reliably.
SOURCE_HALF_HEIGHT = 0.16
# Keep all three semantic slots in each target zone inside the calibrated
# top-grasp workspace.  At +/-0.42 m the outer slot sat only 145 mm from the
# corresponding Panda base, forcing a near-folded singular posture.  Moving
# the zone centres 60 mm inward preserves the left/centre/right task geometry
# while giving every slot a usable elbow branch.
TARGET_X = np.asarray((-0.42, 0.0, 0.42), dtype=np.float64)
TARGET_Y = -0.34
TARGET_HALF_WIDTH = 0.18
TARGET_HALF_HEIGHT = 0.14
SIZE_SCALE = 0.8


@dataclass(frozen=True)
class CausalSceneSpec:
    seed: int
    colors: tuple[int, ...]
    half_extents_m: tuple[float, ...]
    initial_sources: tuple[int, ...]
    initial_positions: tuple[tuple[float, float, float], ...]
    initial_yaws: tuple[float, ...]
    semantic_object_ids: tuple[int, ...]
    domain: str = "id"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def physical_index_for_semantic_id(self, semantic_id: int) -> int:
        return self.semantic_object_ids.index(int(semantic_id))

    def to_scene_spec(self) -> SceneSpec:
        """Materialize this episode as a versioned, explicit alpha_gym SceneSpec."""

        from alpha_gym.scenes.spec import EntitySpec, SceneSpec, SpawnSpec, yaw_to_quat_wxyz

        template = SceneSpec.from_library("causal_dual_franka_v1")
        entities: list[EntitySpec] = []
        for index in range(NUM_OBJECTS):
            x, y, z = self.initial_positions[index]
            quat = yaw_to_quat_wxyz(self.initial_yaws[index])
            entities.append(
                EntitySpec(
                    name=f"block_{index}",
                    type="box",
                    body="dynamic",
                    half_size=self.half_extents_m[index],
                    color=list(COLOR_RGBA[self.colors[index]][:3]),
                    mass=0.065 + 0.035 * (self.half_extents_m[index] / max(self.half_extents_m)),
                    lateral_friction=1.2,
                    spinning_friction=0.05,
                    rolling_friction=0.001,
                    restitution=0.0,
                    linear_damping=0.04,
                    angular_damping=0.04,
                    spawn=SpawnSpec(pose=[x, y, z, *quat.tolist()]),
                )
            )
        source_rgba = ((0.68, 0.76, 0.90, 0.48),) * 3
        target_rgba = (
            (0.95, 0.73, 0.70, 0.56),
            (0.72, 0.91, 0.74, 0.56),
            (0.72, 0.79, 0.96, 0.56),
        )
        for prefix, xs, y, half_width, half_height, rgba_values in (
            (
                "source",
                SOURCE_X,
                SOURCE_Y,
                SOURCE_HALF_WIDTH,
                SOURCE_HALF_HEIGHT,
                source_rgba,
            ),
            (
                "target",
                TARGET_X,
                TARGET_Y,
                TARGET_HALF_WIDTH,
                TARGET_HALF_HEIGHT,
                target_rgba,
            ),
        ):
            for index, rgba in enumerate(rgba_values):
                entities.append(
                    EntitySpec(
                        name=f"{prefix}_pad_{index}",
                        type="site",
                        body="static",
                        half_size=[half_width, half_height, 0.0015],
                        color=list(rgba[:3]),
                        opacity=rgba[3],
                        spawn=SpawnSpec(
                            pose=[float(xs[index]), y, 0.0016, 1.0, 0.0, 0.0, 0.0]
                        ),
                    )
                )
        template.entities = entities
        template.__post_init__()
        return template


def make_scene_spec(seed: int, *, domain: str = "id") -> CausalSceneSpec:
    """Generate the nine-block factorial scene without semantic slot leakage."""

    if domain not in {"id", "visual_ood"}:
        raise ValueError(f"unsupported rendering domain {domain!r}")
    rng = np.random.default_rng(int(seed))
    colors = rng.permutation(np.repeat(np.arange(3, dtype=np.int64), 3))
    size_pool = np.linspace(0.027, 0.043, NUM_OBJECTS, dtype=np.float64) * SIZE_SCALE
    rng.shuffle(size_pool)
    sources = np.empty(NUM_OBJECTS, dtype=np.int64)
    for color in range(3):
        sources[np.flatnonzero(colors == color)] = rng.permutation(3)

    positions = np.zeros((NUM_OBJECTS, 3), dtype=np.float64)
    yaws = rng.uniform(-np.pi, np.pi, size=NUM_OBJECTS)
    for source in range(3):
        members = rng.permutation(np.flatnonzero(sources == source))
        placed: list[int] = []
        for raw_object_id in members:
            object_id = int(raw_object_id)
            extent = float(size_pool[object_id])
            for _ in range(1_000):
                x = float(
                    SOURCE_X[source]
                    + rng.uniform(
                        -SOURCE_HALF_WIDTH + extent + 0.008,
                        SOURCE_HALF_WIDTH - extent - 0.008,
                    )
                )
                y = float(
                    SOURCE_Y
                    + rng.uniform(
                        -SOURCE_HALF_HEIGHT + extent + 0.008,
                        SOURCE_HALF_HEIGHT - extent - 0.008,
                    )
                )
                if all(
                    np.linalg.norm(np.asarray((x, y)) - positions[other, :2])
                    >= np.sqrt(2.0) * (extent + size_pool[other]) + 0.030
                    for other in placed
                ):
                    positions[object_id] = (x, y, extent)
                    placed.append(object_id)
                    break
            else:
                raise RuntimeError(f"failed to place object {object_id} in source {source}")

    semantic_ids = np.empty(NUM_OBJECTS, dtype=np.int64)
    for color in range(3):
        members = np.flatnonzero(colors == color)
        for rank, object_id in enumerate(members[np.argsort(-size_pool[members])]):
            semantic_ids[int(object_id)] = color * 3 + rank
    if sorted(semantic_ids.tolist()) != list(range(NUM_OBJECTS)):  # pragma: no cover
        raise AssertionError("semantic object ids must be a permutation of 0..8")
    return CausalSceneSpec(
        seed=int(seed),
        colors=tuple(int(v) for v in colors),
        half_extents_m=tuple(float(v) for v in size_pool),
        initial_sources=tuple(int(v) for v in sources),
        initial_positions=tuple(
            (float(row[0]), float(row[1]), float(row[2])) for row in positions
        ),
        initial_yaws=tuple(float(v) for v in yaws),
        semantic_object_ids=tuple(int(v) for v in semantic_ids),
        domain=domain,
    )


def target_position(semantic_object_id: int, target_id: int, half_extent_m: float) -> np.ndarray:
    row, column = divmod(int(semantic_object_id), 3)
    return np.asarray(
        (
            TARGET_X[int(target_id)] + (column - 1) * 0.105,
            TARGET_Y + (row - 1) * 0.100,
            float(half_extent_m),
        ),
        dtype=np.float64,
    )


def instruction_for(semantic_object_id: int, source_id: int, target_id: int) -> str:
    color = int(semantic_object_id) // 3
    rank = int(semantic_object_id) % 3
    rank_zh = ("最大的", "中等大小的", "最小的")[rank]
    source_zh = ("左侧", "中央", "右侧")[int(source_id)]
    target_zh = ("左侧", "中央", "右侧")[int(target_id)]
    return f"把{source_zh}源区{rank_zh}{COLOR_NAMES_ZH[color]}方块放到{target_zh}目标区"


__all__ = [
    "COLOR_NAMES",
    "COLOR_NAMES_ZH",
    "COLOR_RGBA",
    "CausalSceneSpec",
    "NUM_OBJECTS",
    "SIZE_SCALE",
    "SOURCE_X",
    "SOURCE_Y",
    "TARGET_X",
    "TARGET_Y",
    "instruction_for",
    "make_scene_spec",
    "target_position",
]
