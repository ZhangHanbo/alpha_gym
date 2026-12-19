"""Research-only, matched size interventions on the shoulder-clearance layouts."""

from dataclasses import replace

from alpha_gym.benchmarks.franka_dual_pnp_compose.scene import CompositionSceneSpec

from .franka_shift import proposal

VERSION = "research_only_franka_intervention_v1"


def scenes(seed: int) -> dict[str, CompositionSceneSpec]:
    """Return every triplet, including scenes that may later fail a feasibility check."""
    original = proposal(seed, shoulder_clearance=True)
    colors = original.legacy_colors
    slots = {(color, source): i for i, (color, source) in enumerate(zip(colors, original.initial_sources))}
    base = list(original.half_extents_m)
    largest, second = sorted(base, reverse=True)[:2]
    color = colors[base.index(largest)]
    left, right = slots[color, 0], slots[color, 2]
    # Exchange with the current holder to preserve the size multiset even when targets overlap.
    for dest, size in zip((left, right), (second, largest) if seed & 8 else (largest, second)):
        holder = base.index(size)
        base[dest], base[holder] = base[holder], base[dest]

    def variant(name, swap_color=None):
        sizes = base.copy()
        if swap_color is not None:
            a, b = slots[swap_color, 0], slots[swap_color, 2]
            sizes[a], sizes[b] = sizes[b], sizes[a]
        ids = tuple(
            3 * c + sum(other == c and size > sizes[i] for other, size in zip(colors, sizes))
            for i, c in enumerate(colors)
        )
        return replace(
            original,
            half_extents_m=tuple(sizes),
            initial_positions=tuple((x, y, z) for (x, y, _), z in zip(original.initial_positions, sizes)),
            semantic_object_ids=ids,
            geometry_version=f"{VERSION}_{name}",
        )

    return dict(base=variant("base"), swap=variant("swap", color), sham=variant("sham", (color + 1) % 3))
