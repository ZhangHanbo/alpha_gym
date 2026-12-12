"""Registered tasks and runtime factories."""

from collections.abc import Iterator, Mapping
from copy import deepcopy
from typing import Any

from alpha_gym.benchmarks._spec import (
    BIMANUALS,
    CONTACT_RICHNESSES,
    DIRECTIONS,
    GENERALIZATION_AXES,
    IMPLEMENTATION_STATUSES,
    LANGUAGE_CONDITIONEDS,
    MOBILE_BASES,
    PREHENSILES,
    TIERS,
    ResetSpec,
    SuccessSpec,
    TaskSpec,
    make_backend,
    reset_options,
)

_REGISTRY: dict[str, TaskSpec] = {}
_TASK_ID_ALIASES = {
    "object_centric.causal_dual_franka_v1": "object_centric.franka_dual_pnp_v1",
    "long_horizon.causal_dual_flexiv_t08_v1": "long_horizon.flexiv_rearrange_v1",
}


class _RegistryView(Mapping[str, TaskSpec]):
    """Read-only registry view whose values cannot mutate global task state."""

    def __getitem__(self, key: str) -> TaskSpec:
        return deepcopy(_REGISTRY[key])

    def __iter__(self) -> Iterator[str]:
        return iter(_REGISTRY)

    def __len__(self) -> int:
        return len(_REGISTRY)


REGISTRY: Mapping[str, TaskSpec] = _RegistryView()


def register(spec: TaskSpec) -> None:
    if spec.task_id in _REGISTRY:
        raise ValueError(f"task already registered: {spec.task_id}")
    if spec.task_id in _TASK_ID_ALIASES:
        raise ValueError(f"task id is a reserved compatibility alias: {spec.task_id}")
    if spec.implementation_status not in IMPLEMENTATION_STATUSES:
        raise ValueError(
            f"task {spec.task_id!r} must declare implementation_status "
            f"∈ {IMPLEMENTATION_STATUSES} (got {spec.implementation_status!r}); "
            "unlabeled tasks are indistinguishable from real ones in results"
        )
    if not spec.task_id or "." not in spec.task_id:
        raise ValueError("task_id must be a non-empty namespaced identifier")
    enums = {
        "direction": (spec.direction, DIRECTIONS),
        "tier": (spec.tier, TIERS),
        "contact_richness": (spec.contact_richness, CONTACT_RICHNESSES),
        "prehensile": (spec.prehensile, PREHENSILES),
        "language_conditioned": (spec.language_conditioned, LANGUAGE_CONDITIONEDS),
        "mobile_base": (spec.mobile_base, MOBILE_BASES),
        "bimanual": (spec.bimanual, BIMANUALS),
    }
    for field, (value, choices) in enums.items():
        if value is not None and value not in choices:
            raise ValueError(f"task {spec.task_id!r}: invalid {field}={value!r}; choose from {choices}")
    unknown_axes = sorted(set(spec.generalization_axes) - set(GENERALIZATION_AXES))
    if unknown_axes:
        raise ValueError(f"task {spec.task_id!r}: unknown generalization axes {unknown_axes}")
    if spec.runtime_id is None and spec.sim_backend != "pybullet":
        raise ValueError(f"task {spec.task_id!r}: unknown sim backend {spec.sim_backend!r}")
    if int(spec.horizon) <= 0:
        raise ValueError(f"task {spec.task_id!r}: horizon must be positive")
    reset_options(spec.reset)
    from alpha_gym.simulations.embodiments import REGISTRY as embodiments

    if spec.embodiment_name not in embodiments:
        raise ValueError(f"task {spec.task_id!r}: unknown embodiment {spec.embodiment_name!r}")
    if spec.success is None:
        raise ValueError(f"task {spec.task_id!r}: success criterion is required")
    if spec.success.predicate is None:
        from alpha_gym.benchmarks import success_registry

        success_registry.get(spec.success.name)
    if spec.scene:
        from alpha_gym.scenes import SceneSpec

        scene = SceneSpec.from_library(spec.scene)
        if len(scene.robots) == 1 and scene.robots[0].embodiment != spec.embodiment_name:
            raise ValueError(
                f"task {spec.task_id!r}: embodiment {spec.embodiment_name!r} does not match "
                f"scene robot {scene.robots[0].embodiment!r}"
            )
        if len(scene.robots) > 1 and spec.runtime_id is None:
            raise ValueError(f"task {spec.task_id!r}: multi-robot scene requires runtime_id")
    if spec.runtime_id is not None:
        from alpha_gym.simulations.runtime_registry import get_runtime_factory

        factory = get_runtime_factory(spec.runtime_id)
        if spec.sim_backend not in factory.supported_backends:
            raise ValueError(
                f"task {spec.task_id!r}: default backend {spec.sim_backend!r} is not supported "
                f"by runtime {spec.runtime_id!r}"
            )
    _REGISTRY[spec.task_id] = deepcopy(spec)


def list_tasks() -> list:
    return sorted(_REGISTRY)


def get(task_id: str) -> TaskSpec:
    canonical_id = _TASK_ID_ALIASES.get(task_id, task_id)
    if canonical_id not in _REGISTRY:
        raise KeyError(f"unknown task {task_id!r}; known: {list_tasks()}")
    return deepcopy(_REGISTRY[canonical_id])


def make(
    task_id: str,
    backend: str | None = None,
    *,
    sim_kwargs_override: dict[str, Any] | None = None,
):
    """Return the task and its Runtime V2 SimBackend facade."""
    spec = get(task_id)
    return spec, make_backend(spec, backend=backend, sim_kwargs_override=sim_kwargs_override)


def make_runtime(task_id: str, backend: str | None = None, **kwargs: Any):
    """Return ``(TaskSpec, SimRuntimeV2)`` for an explicitly registered runtime task."""

    spec = get(task_id)
    if spec.runtime_id is None:
        raise ValueError(f"task {task_id!r} does not declare a RuntimeV2 runtime_id")
    from alpha_gym.simulations.runtime_registry import build_runtime

    backend_name = backend or spec.sim_backend
    kwargs.setdefault("seed", spec.reset.seed if spec.reset.seed is not None else 0)
    return spec, build_runtime(spec.runtime_id, backend=backend_name, **kwargs)


# Eager imports register only the two retained runtime-backed benchmarks.
from alpha_gym.benchmarks import (  # noqa: E402, F401
    flexiv_rearrange,
    franka_dual_pnp,
)

__all__ = [
    "REGISTRY",
    "ResetSpec",
    "SuccessSpec",
    "TaskSpec",
    "get",
    "list_tasks",
    "make",
    "make_runtime",
    "register",
]
