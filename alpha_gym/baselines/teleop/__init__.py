"""Driver protocol and action replay; physical-device adapters are out of scope."""

from alpha_gym.baselines.teleop.base import TeleopDriver
from alpha_gym.baselines.teleop.scripted_replay import ScriptedReplayDriver


def get(name: str) -> type[TeleopDriver]:
    if name == "scripted_replay":
        return ScriptedReplayDriver
    raise KeyError(f"unknown teleop driver {name!r}; available: scripted_replay")


__all__ = ["TeleopDriver", "ScriptedReplayDriver", "get"]
