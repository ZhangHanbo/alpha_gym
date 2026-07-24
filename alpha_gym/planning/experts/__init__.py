"""Planned scripted experts.

Importing this package registers the built-in experts with the eval
runner's scripted-policy registry (`--policy scripted:<name>`); the demo
pipeline uses them directly as `collect(..., policy=PickCubeExpert())`.
"""

from alpha_gym.planning.experts.pick_cube import PickCubeExpert

__all__ = ["PickCubeExpert"]


def _register_builtins() -> None:
    from alpha_gym.benchmarks.evaluation.runner import (
        _SCRIPTED_POLICIES,
        register_scripted_policy,
    )

    if "pick_cube_expert" not in _SCRIPTED_POLICIES:
        register_scripted_policy("pick_cube_expert", PickCubeExpert())


_register_builtins()
