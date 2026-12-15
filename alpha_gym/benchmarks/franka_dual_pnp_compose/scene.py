"""Legacy-semantic scenes mapped onto the verified Franka workspace."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

from alpha_gym.benchmarks.franka_dual_pnp.programs import MoveBlockTask
from alpha_gym.benchmarks.franka_dual_pnp.scene import (
    NUM_OBJECTS,
    SIZE_SCALE,
    SOURCE_X,
    SOURCE_Y,
    TARGET_X,
    TARGET_Y,
    FrankaSceneSpec,
    target_position,
)
from alpha_gym.benchmarks.franka_dual_pnp_compose.legacy_schema import (
    COLOR_NAMES_EN,
    COLOR_NAMES_ZH,
    REGION_NAMES_EN,
    REGION_NAMES_ZH,
    ProgramSpec,
    stable_int,
)

# Current MVP render indices are red/green/blue, while the scientific contract
# is green/red/blue.  Never silently identify these two arrays by position.
LEGACY_TO_RUNTIME_COLOR = (1, 0, 2)
GEOMETRY_VERSION = "franka_reachable_scene_v13_far_to_near_targets"
TARGET_SLOT_OFFSETS_XY = ((-0.10, -0.08), (0.10, -0.08), (0.0, 0.10))
# Keep the outer source columns inside the empirically verified Panda
# workspace while separating neighbouring cubes in both x and y.  Widening
# x alone made the outermost cube unreachable; the asymmetric triangular
# packing supplies the same collision margin without moving it under the
# robot shoulder.
SOURCE_SLOT_OFFSETS_XY = (
    ((-0.04, -0.10), (0.10, 0.03), (-0.04, 0.16)),
    ((-0.09, -0.10), (0.09, 0.03), (0.00, 0.18)),
    ((0.04, -0.10), (-0.10, 0.03), (0.04, 0.16)),
)


@dataclass(frozen=True)
class CompositionSceneSpec:
    seed: int
    legacy_colors: tuple[int, ...]
    half_extents_m: tuple[float, ...]
    initial_sources: tuple[int, ...]
    initial_positions: tuple[tuple[float, float, float], ...]
    initial_yaws: tuple[float, ...]
    semantic_object_ids: tuple[int, ...]
    domain: str = "id"
    geometry_version: str = GEOMETRY_VERSION

    @property
    def runtime_scene(self) -> FrankaSceneSpec:
        return FrankaSceneSpec(
            seed=self.seed,
            colors=tuple(LEGACY_TO_RUNTIME_COLOR[color] for color in self.legacy_colors),
            half_extents_m=self.half_extents_m,
            initial_sources=self.initial_sources,
            initial_positions=self.initial_positions,
            initial_yaws=self.initial_yaws,
            semantic_object_ids=self.semantic_object_ids,
            domain=self.domain,
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @property
    def sha256(self) -> str:
        encoded = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def scene_from_row(row: dict) -> CompositionSceneSpec:
    value = row["scene"]
    return CompositionSceneSpec(
        seed=int(value["seed"]),
        legacy_colors=tuple(value["legacy_colors"]),
        half_extents_m=tuple(value["half_extents_m"]),
        initial_sources=tuple(value["initial_sources"]),
        initial_positions=tuple(tuple(item) for item in value["initial_positions"]),
        initial_yaws=tuple(value["initial_yaws"]),
        semantic_object_ids=tuple(value["semantic_object_ids"]),
        domain=value["domain"],
        geometry_version=value["geometry_version"],
    )


def make_composition_scene(seed: int, *, domain: str = "id") -> CompositionSceneSpec:
    """Preserve the legacy discrete random stream and use new geometry RNG."""

    if domain not in {"id", "visual_ood"}:
        raise ValueError(f"unsupported rendering domain {domain!r}")
    discrete_rng = np.random.default_rng(int(seed))
    legacy_colors = discrete_rng.permutation(np.repeat(np.arange(3, dtype=np.int64), 3))
    size_pool = np.linspace(0.027, 0.043, NUM_OBJECTS, dtype=np.float32)
    discrete_rng.shuffle(size_pool)
    size_pool = size_pool.astype(np.float64) * SIZE_SCALE
    sources = np.empty(NUM_OBJECTS, dtype=np.int64)
    for color in range(3):
        sources[np.flatnonzero(legacy_colors == color)] = discrete_rng.permutation(3)

    geometry_rng = np.random.default_rng(stable_int(f"{GEOMETRY_VERSION}:geometry:{int(seed)}"))
    positions = np.zeros((NUM_OBJECTS, 3), dtype=np.float64)
    yaws = geometry_rng.uniform(-np.pi, np.pi, size=NUM_OBJECTS)
    for source in range(3):
        members = geometry_rng.permutation(np.flatnonzero(sources == source))
        for slot, raw_object_id in enumerate(members):
            object_id = int(raw_object_id)
            extent = float(size_pool[object_id])
            offset_x, offset_y = SOURCE_SLOT_OFFSETS_XY[source][slot]
            jitter = geometry_rng.uniform(-0.008, 0.008, size=2)
            positions[object_id] = (
                float(SOURCE_X[source] + offset_x + jitter[0]),
                float(SOURCE_Y + offset_y + jitter[1]),
                extent,
            )

    semantic_ids = np.empty(NUM_OBJECTS, dtype=np.int64)
    for legacy_color in range(3):
        members = np.flatnonzero(legacy_colors == legacy_color)
        for rank, object_id in enumerate(members[np.argsort(-size_pool[members])]):
            semantic_ids[int(object_id)] = legacy_color * 3 + rank
    if sorted(semantic_ids.tolist()) != list(range(NUM_OBJECTS)):
        raise AssertionError("semantic object IDs must be a permutation of 0..8")
    return CompositionSceneSpec(
        seed=int(seed),
        legacy_colors=tuple(int(value) for value in legacy_colors),
        half_extents_m=tuple(float(value) for value in size_pool),
        initial_sources=tuple(int(value) for value in sources),
        initial_positions=tuple((float(row[0]), float(row[1]), float(row[2])) for row in positions),
        initial_yaws=tuple(float(value) for value in yaws),
        semantic_object_ids=tuple(int(value) for value in semantic_ids),
        domain=domain,
    )


def select_objects(
    scene: CompositionSceneSpec,
    program: ProgramSpec,
    *,
    expert_seed: int,
) -> tuple[tuple[int, ...], ...]:
    """Reproduce legacy object selection and non-overlap semantics."""

    colors = np.asarray(scene.legacy_colors)
    sources = np.asarray(scene.initial_sources)
    sizes = np.asarray(scene.half_extents_m)
    rng = np.random.default_rng(int(expert_seed))
    selected: set[int] = set()
    selections: list[tuple[int, ...]] = []
    for clause in program.clauses:
        if clause.family == "color":
            candidates = np.flatnonzero(colors == int(clause.selector))
            ordered = candidates[np.argsort(-sizes[candidates])]
        elif clause.family == "source":
            candidates = np.flatnonzero(sources == int(clause.selector))
            ordered = candidates[np.argsort(-sizes[candidates])]
        elif clause.family == "rank":
            global_order = np.argsort(-sizes)
            assert clause.count is not None
            count = clause.count
            ordered = global_order[:count] if clause.selector == "largest" else global_order[::-1][:count]
        elif clause.family == "any_color":
            candidates = np.flatnonzero(colors == int(clause.selector))
            assert clause.count is not None
            ordered = rng.permutation(candidates)[: clause.count]
        else:  # pragma: no cover - Clause validates family
            raise ValueError(clause.family)
        result = tuple(int(value) for value in ordered)
        if selected & set(result):
            raise ValueError(f"program {program.program_id} selects an object twice")
        selected.update(result)
        selections.append(result)
    return tuple(selections)


def semantic_subtask(
    scene: CompositionSceneSpec,
    object_id: int,
    target_id: int,
) -> tuple[str, str]:
    semantic_id = scene.semantic_object_ids[object_id]
    color = semantic_id // 3
    rank = semantic_id % 3
    zh_name = ("最大的", "中等大小的", "最小的")[rank] + COLOR_NAMES_ZH[color] + "方块"
    en_name = ("largest", "medium", "smallest")[rank] + " " + COLOR_NAMES_EN[color] + " block"
    return (
        f"将{zh_name}放到{REGION_NAMES_ZH[target_id]}目标区",
        f"move the {en_name} to the {REGION_NAMES_EN[target_id]} target zone",
    )


def move_task(
    scene: CompositionSceneSpec,
    object_id: int,
    target_id: int,
    *,
    target_slot: int | None = None,
) -> MoveBlockTask:
    semantic_id = scene.semantic_object_ids[object_id]
    source_id = scene.initial_sources[object_id]
    _, instruction = semantic_subtask(scene, object_id, target_id)
    if target_slot is None:
        placement = target_position(
            int(semantic_id),
            int(target_id),
            scene.half_extents_m[object_id],
        )
    else:
        if not 0 <= int(target_slot) < len(TARGET_SLOT_OFFSETS_XY):
            raise ValueError(f"target slot must be in [0, 2], got {target_slot}")
        slot_index = int(target_slot)
        # Fill the outer targets from the table center toward the robot base.
        # This keeps later wrist/hand paths from sweeping across blocks that
        # have already been placed in the same target zone.  The right target
        # already follows this ordering; mirror its first two slots on the
        # left target.
        if int(target_id) == 0 and slot_index in (0, 1):
            slot_index = 1 - slot_index
        offset_x, offset_y = TARGET_SLOT_OFFSETS_XY[slot_index]
        placement = np.asarray(
            (
                float(TARGET_X[int(target_id)]) + offset_x,
                float(TARGET_Y) + offset_y,
                float(scene.half_extents_m[object_id]),
            ),
            dtype=np.float64,
        )
    return MoveBlockTask(
        instruction=instruction,
        physical_object_id=int(object_id),
        semantic_object_id=int(semantic_id),
        object_name=f"block_{object_id}",
        source_id=int(source_id),
        target_id=int(target_id),
        target_position=placement,
        target_tolerance_m=0.10,
    )


def z_id(scene: CompositionSceneSpec, object_id: int, target_id: int) -> int:
    return int(scene.semantic_object_ids[object_id]) * 3 + int(target_id)


__all__ = [
    "GEOMETRY_VERSION",
    "LEGACY_TO_RUNTIME_COLOR",
    "SOURCE_SLOT_OFFSETS_XY",
    "TARGET_SLOT_OFFSETS_XY",
    "CompositionSceneSpec",
    "make_composition_scene",
    "move_task",
    "select_objects",
    "semantic_subtask",
    "z_id",
]
