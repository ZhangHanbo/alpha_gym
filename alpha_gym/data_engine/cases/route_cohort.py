"""Outcome-blind, development-only Franka route assignments and geometry audit."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations

import numpy as np

from ..datasets.geometry import bottleneck
from ..util import digest
from .franka_families import FAMILIES, scene
from .franka_intervention import scenes
from .franka_shift import clearance, proposal, reference

CENSUS = "d03fa9cc626b09167781c1311ce40eb3a1f878276701f5fa7f41d812577e70f3"
CONDITIONS = ("base", "swap", "sham")
TASK = "train_atomic_18"
TRAIN = FAMILIES[:4]
DEV = FAMILIES[4:]
ARMS = ("rgb", "no_size", "constant")
SEEDS = (17, 29, 43, 71, 101)


def history(census):
    """All settled historical resets plus the nominal development templates already exposed."""
    refs = reference(census)
    if digest(refs) != CENSUS:
        raise ValueError("Historical census differs from the published audit")
    for seed in [*range(20261220, 20261227), *range(20262000, 20262016)]:
        for mode in (False, True):
            layout = proposal(seed, shoulder_clearance=mode)
            refs[f"previous-{seed}-{int(mode)}"] = np.array(layout.initial_positions)[:, :2]
    return refs


def materialize(family, seed, condition):
    """Transfer the same matched size intervention onto an independent XY template."""
    layout = scene(family, seed)
    variant = scenes(seed)[condition]
    if (layout.legacy_colors, layout.initial_sources, layout.initial_yaws) != (
        variant.legacy_colors,
        variant.initial_sources,
        variant.initial_yaws,
    ):
        raise ValueError("Family changed semantic assignments")
    return replace(
        variant,
        initial_positions=tuple(
            (x, y, z) for (x, y, _), z in zip(layout.initial_positions, variant.half_extents_m)
        ),
        geometry_version=f"{layout.geometry_version}_{family}_{variant.geometry_version}",
    )


def assignments():
    if len(FAMILIES) != 6 or len(set(FAMILIES)) != 6:
        raise ValueError("Require six distinct geometric families")
    schedule = []
    for i, family in enumerate(FAMILIES):
        for j in range(8):
            seed = 20264000 + 16 * (8 * i + j) + 8 * (j % 2) + i
            for condition in CONDITIONS:
                spec = materialize(family, seed, condition)
                target = int(np.argmax(spec.half_extents_m))
                side = spec.initial_sources[target]
                if side != 2 * ((j % 2) ^ (condition == "swap")):
                    raise ValueError("Unbalanced intervention")
                schedule.append(
                    dict(
                        key=f"{family}-{j}-{condition}",
                        family=family,
                        parent=seed,
                        condition=condition,
                        split="train" if family in TRAIN else "development",
                        scene=spec.sha256,
                        target=target,
                        route={0: "direct_left", 2: "stage_right"}[side],
                    )
                )
    if len({r["scene"] for r in schedule}) != len(schedule):
        raise ValueError("Repeated scene")
    return schedule


def instantiate(row):
    spec = materialize(row["family"], row["parent"], row["condition"])
    if spec.sha256 != row["scene"]:
        raise ValueError("Scene changed after assignment")
    return spec


def geometry(schedule, positions, refs):
    """Include all three variants. Different templates must be disjoint even within a split."""
    if set(positions) != {r["key"] for r in schedule} or not refs:
        raise ValueError("Missing geometry or historical reference")
    groups = {r["key"]: r["family"] for r in schedule}
    xy = {key: np.asarray(value, dtype=float) for key, value in positions.items()}
    if any(v.shape != (9, 2) or not np.isfinite(v).all() for v in xy.values()):
        raise ValueError("Invalid scene centres")
    old = min(
        (bottleneck(points, prior), key, other) for key, points in xy.items() for other, prior in refs.items()
    )
    pairs = [(a, b) for a, b in combinations(xy, 2) if groups[a] != groups[b]]
    distinct = min((bottleneck(xy[a], xy[b]), a, b) for a, b in pairs)
    across = min(
        (bottleneck(xy[a], xy[b]), a, b) for a, b in pairs if (groups[a] in TRAIN) != (groups[b] in TRAIN)
    )
    return dict(
        passed=min(old[0], distinct[0]) > 0.05,
        historical_pairs=len(xy) * len(refs),
        family_pairs=len(pairs),
        nearest_history=list(old),
        nearest_family=list(distinct),
        nearest_train_development=list(across),
    )


def plan(census):
    refs = history(census)
    schedule = assignments()
    positions = {}
    for row in schedule:
        spec = instantiate(row)
        clearance(spec, spec.initial_positions)
        positions[row["key"]] = np.asarray(spec.initial_positions)[:, :2]
    return dict(
        schema="alpha_gym.franka.route-development/v1",
        task=TASK,
        schedule=schedule,
        history=digest(refs),
        geometry=geometry(schedule, positions, refs),
        arms=list(ARMS),
        seeds=list(SEEDS),
        execution_seed=SEEDS[0],
        threshold_m=0.05,
    )
