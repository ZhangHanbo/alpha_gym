"""Two prospective Franka layout families for replication, independent of split assignment."""

from dataclasses import replace

import numpy as np

from alpha_gym.benchmarks.franka_dual_pnp.scene import SOURCE_X, SOURCE_Y
from alpha_gym.benchmarks.franka_dual_pnp_compose.scene import CompositionSceneSpec, make_composition_scene

# Millimetres from the source pad centres. Outer pads mirror one another.
# The first centre pad has two blocks on its longitudinal axis and an offset
# middle block. The second has a far row of two blocks and a nearer singleton.
_LAYOUTS_MM = {
    "offset_spine": (
        ((0, -104), (72, 0), (0, 104)),
        ((8, -104), (86, 4), (-47, 18)),
    ),
    "upper_shelf": (
        ((-81, 98), (81, 98), (-65, -50)),
        ((40, -30), (-46, 95), (85, 105)),
    ),
}
FAMILIES = tuple(_LAYOUTS_MM)
VERSION = "research_only_franka_replication_v1"


def scene(family: str, seed: int) -> CompositionSceneSpec:
    """Apply the fixed template with up to 2 mm per-axis jitter. Never retry a seed."""
    if family not in _LAYOUTS_MM:
        raise ValueError(f"Unknown Franka replication family: {family}")
    centre, outer = _LAYOUTS_MM[family]
    original = make_composition_scene(seed)
    rng = np.random.default_rng([seed, 20266000])
    xyz = np.array(original.initial_positions)
    for pad, x in enumerate(SOURCE_X):
        members = rng.permutation(np.flatnonzero(np.array(original.initial_sources) == pad))
        offsets = np.array(centre if pad == 1 else outer, dtype=float)
        if pad == 2:
            offsets[:, 0] *= -1
        offsets += rng.uniform(-2, 2, size=offsets.shape)
        xyz[members, :2] = [x, SOURCE_Y] + offsets / 1000
    return replace(
        original,
        initial_positions=tuple(map(tuple, xyz.tolist())),
        geometry_version=f"{VERSION}_{family}",
    )
