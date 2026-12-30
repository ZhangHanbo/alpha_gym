"""Seeded placement and bounded native reset for both pinned LIBERO forks."""

from __future__ import annotations

from typing import Any


def prepare_seeded_reset(native: Any) -> None:
    # A soft reset samples site-relative placements using the previous
    # fixture transform, then adds the newly sampled fixture offset again.
    env = getattr(native, "env", None)
    conditional = getattr(env, "conditional_placement_initializer", None)
    if env is not None and getattr(conditional, "samplers", None):
        env.hard_reset = True


def bounded_reset(native: Any) -> dict[str, Any]:
    """Avoid ControlEnv.reset's unbounded retry and suppression of unrelated errors."""
    from robosuite.utils.errors import RandomizationError

    env = native.env
    for attempt in range(10):
        # BDDLBaseDomain._load_model appends the same property initializers
        # on every rebuild, consuming extra RNG draws on subsequent resets.
        if env.hard_reset:
            env.object_property_initializers.clear()
        try:
            return env.reset()
        except RandomizationError:
            if attempt == 9:
                raise
    raise AssertionError("unreachable")
