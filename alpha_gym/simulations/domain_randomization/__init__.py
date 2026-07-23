"""Domain randomization.

The DR API is one entry point — ``apply(backend, spec)`` — that every
``SimBackend.apply_dr`` calls. The spec is a flat mapping ``key → params``
where keys come from the COLOSSEUM-aligned 14-axis vocabulary
(see ``alpha_gym/benchmarks/evaluation/perturbations.py``).

Each backend can honour a subset of keys; unsupported keys raise
``NotImplementedError`` per-key so callers know exactly what was skipped
rather than silently dropping randomization.
"""

from __future__ import annotations

from typing import Any, Mapping, Set

# Canonical key vocabulary. COLOSSEUM 14 axes + a few legacy names that
# `tasks/object_centric/franka_tabletop.py` already declares.
KNOWN_KEYS: Set[str] = {
    # Original M5 keys (kept for backward compat)
    "lighting", "texture", "dynamics", "camera_intrinsics", "camera_extrinsics",
    # COLOSSEUM 14 axes
    "object_color", "object_texture", "object_size", "object_mass", "object_friction",
    "lighting_intensity", "lighting_color",
    "background_texture",
    "table_height", "table_friction",
    "distractor_count",
    "camera_pose", "rgb_noise", "depth_noise",
}


def apply(backend: Any, spec: Mapping[str, Any]) -> None:
    """Dispatch a DR spec to the backend.

    Backends route to per-modality methods. The default contract: for each
    key the backend looks up ``self._dr_<key>`` and calls it; missing
    handler → NotImplementedError so the eval matrix can mark the run as
    "skipped".
    """
    if not isinstance(spec, Mapping):
        raise TypeError(f"DR spec must be a mapping, got {type(spec)}")

    unknown = set(spec) - KNOWN_KEYS
    if unknown:
        raise NotImplementedError(
            f"Unknown DR keys {sorted(unknown)}; supported keys are {sorted(KNOWN_KEYS)}"
        )

    for key, params in spec.items():
        handler_name = f"_dr_{key}"
        handler = getattr(backend, handler_name, None)
        if handler is None:
            # Backend doesn't support this axis; this is allowed (some
            # backends are color-only, etc.) but flagged for visibility.
            backend_name = getattr(backend, "name", type(backend).__name__)
            raise NotImplementedError(
                f"backend {backend_name!r} does not implement DR axis {key!r} "
                f"(expected method `{handler_name}`)"
            )
        handler(params)


__all__ = ["KNOWN_KEYS", "apply"]
