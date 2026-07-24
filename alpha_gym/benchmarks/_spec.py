"""TaskSpec — declarative task description (sim-agnostic).

A `TaskSpec` is the contract between a research direction (e.g. dexterous
grasping) and the simulator backends that execute it. Tasks set the spec;
backends consume it. The spec is intentionally JSON-friendly so it can be
versioned in YAML and passed across LLM agents.

The spec carries a small **taxonomy** (tier × direction × orthogonal flags)
so the eval runner can filter, e.g. ``tier="long_horizon" and
language_conditioned="free_form" and mobile_base="wheeled"``. See
``docs/TAXONOMY.md`` for the full table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence

# Type aliases for the taxonomy axes. Kept as Literal so static checkers and
# JSON schemas can validate; runtime stays plain str.
Direction = Literal["dexterous", "object_centric", "articulated", "mobile", "long_horizon"]
Tier = Literal["primitive", "composed", "long_horizon"]

# Machine-checkable honesty about what a task actually is:
#   implemented       — env_id + robot construct and run the ADVERTISED task;
#                       success comes from a real predicate or the env's own
#                       criterion (declared via `native_success`).
#   smoke_placeholder — runs a REAL env, but not the advertised task (e.g. a
#                       Franka-arm stand-in for a future dexterous task).
#                       Numbers are pipeline smoke, not task results.
#   spec_only         — declarative roadmap; construction fails or loads an
#                       unrelated env. Never cite its numbers.
ImplementationStatus = Literal["implemented", "smoke_placeholder", "spec_only"]
IMPLEMENTATION_STATUSES: tuple = ("implemented", "smoke_placeholder", "spec_only")
ContactRichness = Literal["sparse", "dense", "force_critical"]
Prehensile = Literal["prehensile", "non_prehensile", "mixed"]
LanguageConditioned = Literal["none", "template", "free_form"]
MobileBase = Literal["fixed", "wheeled", "legged"]
Bimanual = Literal["single_arm", "bimanual", "multi"]

GeneralizationAxis = Literal["object", "instance", "scene", "instruction", "embodiment"]


@dataclass
class ResetSpec:
    """How to put the world into a starting state for an episode."""

    seed: Optional[int] = None
    qpos_overrides: Mapping[str, Any] = field(default_factory=dict)
    object_placements: List[Dict[str, Any]] = field(default_factory=list)
    randomization_keys: Sequence[str] = ()  # which DR knobs to refresh per reset


@dataclass
class SuccessSpec:
    """Programmatic success check.

    `predicate` is a callable that receives the latest backend obs+info dict
    and returns a bool. When tasks are loaded from YAML the predicate is
    looked up by name in `alpha_gym.benchmarks.success_registry`.
    """

    name: str
    predicate: Optional[Callable[[Dict[str, Any]], bool]] = None
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskSpec:
    """Top-level task description."""

    task_id: str                        # e.g. "dexterous.cabinet_open"
    direction: str                      # one of dexterous|object_centric|articulated|mobile|long_horizon
    embodiment_name: str                # key into alpha_gym.simulations.embodiments.REGISTRY
    # Honesty flag — REQUIRED at registration (see ImplementationStatus).
    # Default "" is invalid on purpose: register() rejects unlabeled tasks.
    implementation_status: str = ""
    sim_backend: str = "maniskill"      # which SimBackend to spawn
    sim_kwargs: Dict[str, Any] = field(default_factory=dict)
    asset_uris: Sequence[str] = ()      # registry names or absolute URIs
    reset: ResetSpec = field(default_factory=ResetSpec)
    success: Optional[SuccessSpec] = None
    horizon: int = 200
    metadata: Dict[str, Any] = field(default_factory=dict)

    # ── Taxonomy axes (M6+) ────────────────────────────────────────────────
    # All optional with safe defaults so existing tasks don't have to change.
    tier: Tier = "primitive"
    contact_richness: Optional[ContactRichness] = None
    prehensile: Optional[Prehensile] = None
    language_conditioned: LanguageConditioned = "none"
    mobile_base: MobileBase = "fixed"
    bimanual: Bimanual = "single_arm"
    generalization_axes: Sequence[GeneralizationAxis] = ()

    # Default subtask labels for long_horizon tier; can be overridden in metadata.
    subtask_labels: Sequence[str] = ()


# Set of valid values per axis — exposed so docs and tests can iterate.
DIRECTIONS: tuple = ("dexterous", "object_centric", "articulated", "mobile", "long_horizon")
TIERS: tuple = ("primitive", "composed", "long_horizon")
CONTACT_RICHNESSES: tuple = ("sparse", "dense", "force_critical")
PREHENSILES: tuple = ("prehensile", "non_prehensile", "mixed")
LANGUAGE_CONDITIONEDS: tuple = ("none", "template", "free_form")
MOBILE_BASES: tuple = ("fixed", "wheeled", "legged")
BIMANUALS: tuple = ("single_arm", "bimanual", "multi")
GENERALIZATION_AXES: tuple = ("object", "instance", "scene", "instruction", "embodiment")


import logging

_log = logging.getLogger(__name__)
_warned_reset_fields: set = set()


def make_backend(spec: TaskSpec):
    """Instantiate the SimBackend specified by `spec`.

    Imports are lazy so callers without a particular backend installed can
    still import the spec module. ``spec.horizon`` is forwarded as the env's
    ``max_episode_steps`` (unless sim_kwargs overrides it) so the declared
    horizon actually governs truncation instead of the env's registered
    default.
    """
    from alpha_gym.simulations.embodiments import get as get_embodiment

    embodiment = get_embodiment(spec.embodiment_name)

    if spec.task_id not in _warned_reset_fields and (
        spec.reset.qpos_overrides or spec.reset.object_placements
    ):
        _warned_reset_fields.add(spec.task_id)
        _log.warning(
            "task %s declares ResetSpec qpos_overrides/object_placements, "
            "which no backend consumes yet (spec.reset.seed IS honored as "
            "the task's seed offset)", spec.task_id,
        )

    kwargs = dict(spec.sim_kwargs)
    kwargs.setdefault("max_episode_steps", spec.horizon)

    name = spec.sim_backend
    if name == "maniskill":
        from alpha_gym.simulations.maniskill_backend import ManiSkillBackend

        return ManiSkillBackend(embodiment=embodiment, **kwargs)
    if name == "pybullet":
        from alpha_gym.simulations.pybullet_backend import PyBulletBackend

        return PyBulletBackend(embodiment=embodiment, **kwargs)
    if name == "isaaclab":
        from alpha_gym.simulations.isaaclab_backend import IsaacLabBackend

        return IsaacLabBackend(embodiment=embodiment, **kwargs)
    raise ValueError(f"unknown sim_backend {name!r}")
