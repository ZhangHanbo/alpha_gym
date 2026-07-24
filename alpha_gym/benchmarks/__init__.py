"""Per-direction task suites.

Each subpackage corresponds to a research direction:
  - dexterous       : dexterous-hand grasping
  - object_centric  : object-centric manipulation + sim2real
  - articulated     : interactive articulated object modeling
  - mobile          : long-horizon mobile manipulation

Use `alpha_gym.benchmarks.list()` to see registered task ids and `make(task_id)`
to instantiate the (TaskSpec, SimBackend) pair.
"""

from alpha_gym.benchmarks._spec import ResetSpec, SuccessSpec, TaskSpec, make_backend

REGISTRY: dict = {}


def register(spec: TaskSpec) -> None:
    if spec.task_id in REGISTRY:
        raise ValueError(f"task already registered: {spec.task_id}")
    from alpha_gym.benchmarks._spec import IMPLEMENTATION_STATUSES

    if spec.implementation_status not in IMPLEMENTATION_STATUSES:
        raise ValueError(
            f"task {spec.task_id!r} must declare implementation_status "
            f"∈ {IMPLEMENTATION_STATUSES} (got {spec.implementation_status!r}); "
            "unlabeled tasks are indistinguishable from real ones in results"
        )
    REGISTRY[spec.task_id] = spec


def list_tasks() -> list:
    return sorted(REGISTRY)


def get(task_id: str) -> TaskSpec:
    if task_id not in REGISTRY:
        raise KeyError(f"unknown task {task_id!r}; known: {list_tasks()}")
    return REGISTRY[task_id]


def make(task_id: str, backend: str | None = None):
    """Return (spec, backend_instance) for the named task.

    ``backend`` overrides the task's default simulator ("maniskill" |
    "pybullet" | "isaaclab") — owned-scene tasks run on any backend that
    passes the capability gate.
    """
    spec = get(task_id)
    backend_instance = make_backend(spec, backend=backend)
    return spec, backend_instance


# Eager-import direction packages so their `register()` calls run.
from alpha_gym.benchmarks import (  # noqa: E402, F401
    articulated,
    dexterous,
    long_horizon,
    mobile,
    object_centric,
)

__all__ = [
    "REGISTRY",
    "ResetSpec",
    "SuccessSpec",
    "TaskSpec",
    "get",
    "list_tasks",
    "make",
    "register",
]
