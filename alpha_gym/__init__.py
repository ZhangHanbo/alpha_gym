"""Robotics playgrounds and native benchmarks with a common environment API."""

from importlib.metadata import PackageNotFoundError, version

from alpha_gym.catalog import list_benchmarks, list_instances
from alpha_gym.core import ActionSpec, Case, Env, Observation, iter_cases, migrate_case, resolve_case
from alpha_gym.envs import (
    EnvCapabilities,
    StepRejectedError,
    StepUncertainError,
    describe,
    list_envs,
    list_tasks,
    make_env,
    preflight,
    register_playground_preset,
)
from alpha_gym.station import attach_station

try:
    __version__ = version("alpha_gym")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = [
    "list_benchmarks",
    "list_instances",
    "resolve_case",
    "iter_cases",
    "migrate_case",
    "ActionSpec",
    "Env",
    "Case",
    "Observation",
    "__version__",
    "attach_station",
    "EnvCapabilities",
    "StepRejectedError",
    "StepUncertainError",
    "describe",
    "preflight",
    "list_envs",
    "list_tasks",
    "make_env",
    "register_playground_preset",
]
