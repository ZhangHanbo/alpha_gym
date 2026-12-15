"""Robotics playgrounds and native benchmarks with a common environment API."""

from importlib.metadata import PackageNotFoundError, version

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
