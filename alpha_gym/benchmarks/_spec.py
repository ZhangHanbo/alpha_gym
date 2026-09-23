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

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal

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

    seed: int | None = None
    qpos_overrides: Mapping[str, Any] = field(default_factory=dict)
    object_placements: list[dict[str, Any]] = field(default_factory=list)
    randomization_keys: Sequence[str] = ()  # which DR knobs to refresh per reset


@dataclass
class SuccessSpec:
    """Programmatic success check.

    `predicate` is a callable that receives the latest backend obs+info dict
    and returns a bool. When tasks are loaded from YAML the predicate is
    looked up by name in `alpha_gym.benchmarks.success_registry`.
    """

    name: str
    predicate: Callable[[dict[str, Any]], bool] | None = None
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskSpec:
    """Top-level task description."""

    task_id: str                        # e.g. "dexterous.cabinet_open"
    direction: str                      # one of dexterous|object_centric|articulated|mobile|long_horizon
    embodiment_name: str                # key into alpha_gym.simulations.embodiments.REGISTRY
    # Honesty flag — REQUIRED at registration (see ImplementationStatus).
    # Default "" is invalid on purpose: register() rejects unlabeled tasks.
    implementation_status: str = ""
    # Optional owned SceneSpec name (alpha_gym/scenes/library/<scene>.yaml).
    # The declared runtime factory owns assembly and supported projections.
    scene: str | None = None
    sim_backend: str = "pybullet"      # DEFAULT backend (make() can override)
    runtime_id: str | None = None        # explicit RuntimeV2 factory id
    sim_kwargs: dict[str, Any] = field(default_factory=dict)
    asset_uris: Sequence[str] = ()      # registry names or absolute URIs
    reset: ResetSpec = field(default_factory=ResetSpec)
    success: SuccessSpec | None = None
    horizon: int = 200
    metadata: dict[str, Any] = field(default_factory=dict)

    # ── Taxonomy axes (M6+) ────────────────────────────────────────────────
    # All optional with safe defaults so existing tasks don't have to change.
    tier: Tier = "primitive"
    contact_richness: ContactRichness | None = None
    prehensile: Prehensile | None = None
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


def reset_options(spec: ResetSpec) -> dict[str, Any]:
    """Serialize and validate ResetSpec for the simulator reset pipeline."""

    from alpha_gym.simulations.reset import (
        normalize_object_placements,
        validate_randomization_keys,
    )

    if not isinstance(spec.qpos_overrides, Mapping):
        raise TypeError("ResetSpec.qpos_overrides must be a mapping")
    result: dict[str, Any] = {}
    if spec.qpos_overrides:
        result["qpos_overrides"] = deepcopy(dict(spec.qpos_overrides))
    if spec.object_placements:
        normalize_object_placements(spec.object_placements)
        result["object_placements"] = deepcopy(spec.object_placements)
    keys = validate_randomization_keys(spec.randomization_keys)
    if keys:
        result["randomization_keys"] = keys
    return result


def make_backend(
    spec: TaskSpec,
    backend: str | None = None,
    *,
    sim_kwargs_override: Mapping[str, Any] | None = None,
):
    """Build the declared Runtime V2 and retain the SimBackend facade API.

    Runtime factories own scene assembly. Removed legacy simulator adapters
    are never used as fallback for an undeclared task/runtime combination.
    """
    from alpha_gym.simulations.embodiments import get as get_embodiment
    from alpha_gym.simulations.runtime_registry import build_runtime, get_runtime_factory
    from alpha_gym.simulations.runtime_v2 import RuntimeV2SimBackendAdapter

    if spec.runtime_id is None:
        raise ValueError(f"task {spec.task_id!r} requires an explicit RuntimeV2 runtime_id")
    factory = get_runtime_factory(spec.runtime_id)
    kwargs = dict(spec.sim_kwargs)
    if sim_kwargs_override:
        kwargs.update(sim_kwargs_override)
    kwargs.setdefault("seed", spec.reset.seed if spec.reset.seed is not None else 0)
    kwargs.setdefault("max_episode_steps", spec.horizon)
    if int(kwargs["max_episode_steps"]) <= 0:
        raise ValueError("max_episode_steps must be positive")
    runtime = build_runtime(spec.runtime_id, backend=backend or spec.sim_backend, **kwargs)
    try:
        adapter = RuntimeV2SimBackendAdapter(
            runtime,
            action_adapter=factory.action_adapter,
            embodiment=get_embodiment(spec.embodiment_name),
            primary_robot=factory.primary_robot,
            owns_runtime=True,
            default_camera=factory.default_camera,
        )
        adapter.configure_reset(reset_options(spec.reset))
        return adapter
    except Exception:
        runtime.close()
        raise
