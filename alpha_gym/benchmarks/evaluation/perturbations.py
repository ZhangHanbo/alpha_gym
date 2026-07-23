"""COLOSSEUM-style perturbation suite.

14 axes from `THE COLOSSEUM` (Pumacay et al. 2024) — the object-centric
sim2real survey explicitly recommends this as alpha_gym's perturbation
standard. Each axis is one DR key + a "default sweep" (range, step) used
by the eval runner's ``--perturb single`` and ``--perturb multi`` modes.

Single mode: sweep one axis at a time, hold others at nominal.
Multi mode: stack all 14 axes simultaneously at their high-end.
None mode:  no perturbation (control / nominal).

Per-axis sweep is small (~3 levels) so the matrix doesn't explode. The
recipe is conservative; researchers tighten or loosen per task in
``alpha_gym/benchmarks/evaluation/splits/<task_id>.json``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class PerturbationAxis:
    """One COLOSSEUM axis: maps to one DR key, has a default level sweep."""

    key: str
    levels: Tuple[Any, ...]    # 3 values: nominal (level 0), mid (1), severe (2)
    description: str


COLOSSEUM_AXES: Tuple[PerturbationAxis, ...] = (
    PerturbationAxis("object_color",
                     ((1.0, 1.0, 1.0), (0.7, 0.5, 0.3), (0.1, 0.8, 0.9)),
                     "Object RGB tint."),
    PerturbationAxis("object_texture",
                     ("nominal", "checkerboard", "marble"),
                     "Object texture map."),
    PerturbationAxis("object_size",
                     (1.0, 0.9, 0.8),
                     "Object scale multiplier (1.0 = nominal)."),
    PerturbationAxis("object_mass",
                     (1.0, 0.8, 1.5),
                     "Object mass multiplier."),
    PerturbationAxis("object_friction",
                     (1.0, 0.7, 1.5),
                     "Object friction coefficient multiplier."),
    PerturbationAxis("lighting_intensity",
                     (1.0, 0.5, 0.1),
                     "Lighting intensity multiplier (1.0 = nominal, 0.1 ≈ 1 lux)."),
    PerturbationAxis("lighting_color",
                     ((1.0, 1.0, 1.0), (1.0, 0.6, 0.3), (0.3, 0.6, 1.0)),
                     "Lighting RGB tint (warm / cool)."),
    PerturbationAxis("background_texture",
                     ("nominal", "wood", "white_noise"),
                     "Background / wall texture."),
    PerturbationAxis("table_height",
                     (0.0, 0.015, -0.03),
                     "Table height delta in meters (±3cm)."),
    PerturbationAxis("table_friction",
                     (1.0, 0.7, 1.5),
                     "Table friction coefficient multiplier."),
    PerturbationAxis("distractor_count",
                     (0, 5, 10),
                     "Number of clutter distractor objects on table."),
    PerturbationAxis("camera_pose",
                     ((0.0, 0.0, 0.0), (0.05, 0.05, 0.087), (0.10, 0.10, 0.175)),
                     "Camera pose jitter (dx, dy, dyaw_rad)."),
    PerturbationAxis("rgb_noise",
                     (0.0, 0.02, 0.05),
                     "Gaussian RGB noise sigma (in [0,1])."),
    PerturbationAxis("depth_noise",
                     (0.0, 0.005, 0.02),
                     "Gaussian depth noise sigma in meters."),
)


def axis_by_key(key: str) -> PerturbationAxis:
    for ax in COLOSSEUM_AXES:
        if ax.key == key:
            return ax
    raise KeyError(f"unknown perturbation axis {key!r}")


def single_axis_sweep(*, levels: Iterable[int] = (1, 2)) -> List[Tuple[str, Dict[str, Any]]]:
    """Yield (label, dr_spec) for every (axis × level) combination.

    label = e.g. ``"single:lighting_intensity:level1"``.
    dr_spec is a dict ready to pass to ``backend.apply_dr``.
    """
    out: List[Tuple[str, Dict[str, Any]]] = []
    for ax in COLOSSEUM_AXES:
        for lv in levels:
            spec = {ax.key: ax.levels[lv]}
            label = f"single:{ax.key}:level{lv}"
            out.append((label, spec))
    return out


def multi_axis_combined(level: int = 1) -> Tuple[str, Dict[str, Any]]:
    """All 14 axes at the same level → one stacked spec."""
    spec = {ax.key: ax.levels[level] for ax in COLOSSEUM_AXES}
    return f"multi:level{level}", spec


def nominal_spec() -> Tuple[str, Dict[str, Any]]:
    return "nominal", {ax.key: ax.levels[0] for ax in COLOSSEUM_AXES}


__all__ = [
    "PerturbationAxis",
    "COLOSSEUM_AXES",
    "axis_by_key",
    "single_axis_sweep",
    "multi_axis_combined",
    "nominal_spec",
]
