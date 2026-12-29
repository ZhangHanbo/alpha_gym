"""Seeded placement and bounded native reset for both pinned LIBERO forks."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_SELECTED: ContextVar[object | None] = ContextVar("training_libero_backend", default=None)


@contextmanager
def training_scope(env: Any) -> Iterator[None]:
    """Restrict training resets to the chosen backend in this execution context."""
    case = getattr(env, "case", None)
    backend = None
    if (
        getattr(case, "env_id", None) in ("libero_classic", "libero_pro")
        and getattr(case, "protocol_id", None) is None
        and getattr(case, "instance", None) is None
    ):
        backend = getattr(env, "_backend", None)
    token = _SELECTED.set(backend)
    try:
        yield
    finally:
        _SELECTED.reset(token)


def selected(backend: object) -> bool:
    return backend is not None and _SELECTED.get() is backend


def reset_training(native: Any) -> None:
    prepare_seeded_reset(native)
    bounded_reset(native)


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
