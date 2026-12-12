"""Robotics playgrounds and native benchmarks with a common environment API."""

from importlib.metadata import PackageNotFoundError, version

from alpha_gym.envs import list_envs, list_tasks, make_env, register_playground_preset

try:
    __version__ = version("alpha_gym")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = ["__version__", "list_envs", "list_tasks", "make_env", "register_playground_preset"]
