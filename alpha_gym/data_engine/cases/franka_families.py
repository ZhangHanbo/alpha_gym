"""Fixed research layouts. Keep every seed and intervention of one family in the same split."""

from dataclasses import replace

import numpy as np

from alpha_gym.benchmarks.franka_dual_pnp.scene import SOURCE_X, SOURCE_Y
from alpha_gym.benchmarks.franka_dual_pnp_compose.scene import CompositionSceneSpec, make_composition_scene

# The centre pad determines the name. Its apex points away from or towards the
# target row, its diagonal rises or falls with world X, or its elbow is left/right.
# Each outer pad also has a distinct packing, mirrored to avoid a side cue.
# Millimetres relative to the pad centre. Outer X points towards the midline.
_TEMPLATES_MM = {
    "apex_far": (
        ((-82, -85), (82, -85), (0, 102)),
        ((84, -102), (-20, 0), (84, 102)),
    ),
    "apex_near": (
        ((-82, 85), (82, 85), (0, -102)),
        ((-31, -33), (84, 38), (-33, 103)),
    ),
    "diagonal_rising": (
        ((-84, -105), (0, 0), (84, 105)),
        ((77, -102), (-28, -28), (-27, 103)),
    ),
    "diagonal_falling": (
        ((-84, 105), (0, 0), (84, -105)),
        ((74, -97), (83, 36), (-33, 104)),
    ),
    "corner_left": (
        ((-82, -97), (-82, 97), (82, -97)),
        ((-4, -105), (74, 10), (-18, 100)),
    ),
    "corner_right": (
        ((82, -97), (82, 97), (-82, -97)),
        ((3, -101), (-28, 32), (81, 104)),
    ),
}
FAMILIES = tuple(_TEMPLATES_MM)  # First four for training, final two for development.
VERSION = "research_only_franka_families_v1"


def scene(family: str, seed: int) -> CompositionSceneSpec:
    """Preserve size, yaw, colour, semantic identity and source membership. Never resample."""
    if family not in _TEMPLATES_MM:
        raise ValueError(f"Unknown Franka family: {family}")
    centre, outer = _TEMPLATES_MM[family]
    original = make_composition_scene(seed)
    rng = np.random.default_rng([seed, 20264000])
    xyz = np.array(original.initial_positions)
    for pad, x in enumerate(SOURCE_X):
        objects = rng.permutation(np.flatnonzero(np.array(original.initial_sources) == pad))
        offsets = np.array(centre if pad == 1 else outer, dtype=float)
        if pad == 2:
            offsets[:, 0] *= -1
        offsets += rng.uniform(-2.0, 2.0, offsets.shape)
        xyz[objects, :2] = [x, SOURCE_Y] + offsets / 1000
    return replace(
        original,
        initial_positions=tuple(map(tuple, xyz.tolist())),
        geometry_version=f"{VERSION}_{family}",
    )
