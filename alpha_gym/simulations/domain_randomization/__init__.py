"""Domain randomization.

The DR API is one entry point — ``apply(backend, spec)`` — that every
``SimBackend.apply_dr`` calls. The spec is a flat mapping ``key → params``
where keys come from the COLOSSEUM-aligned 14-axis vocabulary
(see ``alpha_gym/benchmarks/evaluation/perturbations.py``).

Backends implement per-axis handlers named ``_dr_<key>`` (the ManiSkill set
lives in ``alpha_gym.simulations.domain_randomization.maniskill``). A handler
that understands an axis but cannot apply it to the CURRENT scene (no
sensors, GPU-initialized sim, no table, …) raises `DRSkip` with a reason;
``apply`` records it in the returned `DRReport` instead of failing the run.

Dispatch modes:
- ``on_missing="raise"`` (default): a spec key with no ``_dr_<key>`` handler
  raises NotImplementedError — callers know exactly what was unsupported.
- ``on_missing="skip"``: the missing axis is recorded in ``report.skipped``
  as ``(axis, "no handler")`` — used by the eval runner so one unsupported
  axis in a multi-axis spec doesn't void the whole cell.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

# Canonical key vocabulary. COLOSSEUM 14 axes + a few legacy names that
# tasks/object_centric/franka_tabletop.py already declares.
KNOWN_KEYS: set[str] = {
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


class DRSkip(RuntimeError):
    """Raised by a handler when an axis is understood but cannot apply to
    THIS scene/backend state. Recorded as skipped, never fatal."""


@dataclass
class DRReport:
    """Outcome of one ``apply`` call: which axes ran, which were skipped."""

    backend: str
    applied: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (axis, reason)

    def as_labels(self) -> tuple[str, str]:
        """CSV-friendly ("a,b,c", "x:reason;y:reason") pair."""
        return (
            ",".join(self.applied),
            ";".join(f"{axis}:{reason}" for axis, reason in self.skipped),
        )


def apply(backend: Any, spec: Mapping[str, Any], *, on_missing: str = "raise") -> DRReport:
    """Dispatch a DR spec to the backend's ``_dr_<key>`` handlers.

    Unknown keys (outside ``KNOWN_KEYS``) always raise NotImplementedError —
    they indicate a typo or vocabulary drift, not a capability gap.
    """
    if not isinstance(spec, Mapping):
        raise TypeError(f"DR spec must be a mapping, got {type(spec)}")
    if on_missing not in ("raise", "skip"):
        raise ValueError(f"on_missing must be 'raise' or 'skip', got {on_missing!r}")

    unknown = set(spec) - KNOWN_KEYS
    if unknown:
        raise NotImplementedError(
            f"Unknown DR keys {sorted(unknown)}; supported keys are {sorted(KNOWN_KEYS)}"
        )

    backend_name = getattr(backend, "name", type(backend).__name__)
    report = DRReport(backend=backend_name)
    for key, params in spec.items():
        handler_name = f"_dr_{key}"
        handler = getattr(backend, handler_name, None)
        if handler is None:
            if on_missing == "raise":
                raise NotImplementedError(
                    f"backend {backend_name!r} does not implement DR axis {key!r} "
                    f"(expected method `{handler_name}`)"
                )
            report.skipped.append((key, "no handler"))
            continue
        try:
            handler(params)
        except DRSkip as exc:
            report.skipped.append((key, str(exc)))
        else:
            report.applied.append(key)
    return report


__all__ = ["KNOWN_KEYS", "DRSkip", "DRReport", "apply"]
