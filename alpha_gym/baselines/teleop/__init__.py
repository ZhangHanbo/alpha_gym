"""Teleoperation drivers.

A `TeleopDriver` exposes a uniform protocol — `start()`, `step(obs)`, `stop()` —
across hardware (keyboard, SpaceMouse, Quest 3, GELLO, ALOHA leader,
kinematic twin) and the synthetic ScriptedReplayDriver for testing.

Recording goes through the ONE validated collection path:
``alpha_gym.baselines.data_gen.collect(task_id, method="teleop",
teleop_driver=...)`` — it validates episodes, tags provenance, and routes
rejects, which the old bare ``record_episode`` helper did not.

Public API:
    from alpha_gym.baselines.teleop import KeyboardDriver, ScriptedReplayDriver
"""

from alpha_gym.baselines.teleop.base import TeleopDriver
from alpha_gym.baselines.teleop.keyboard import KeyboardDriver, TerminalKeyReader
from alpha_gym.baselines.teleop.scripted_replay import ScriptedReplayDriver

__all__ = [
    "TeleopDriver",
    "TerminalKeyReader",
    "KeyboardDriver",
    "ScriptedReplayDriver",
]


def get(name: str) -> "type[TeleopDriver]":
    """Return a driver class by name. Hardware drivers lazy-import."""
    if name == "keyboard":
        return KeyboardDriver
    if name == "scripted_replay":
        return ScriptedReplayDriver
    if name == "spacemouse":
        from alpha_gym.baselines.teleop.spacemouse import SpaceMouseDriver
        return SpaceMouseDriver
    if name == "quest3":
        from alpha_gym.baselines.teleop.quest3 import Quest3Driver
        return Quest3Driver
    if name == "gello":
        from alpha_gym.baselines.teleop.gello import GelloDriver
        return GelloDriver
    if name == "kinematic_twin":
        from alpha_gym.baselines.teleop.kinematic_twin import KinematicTwinDriver
        return KinematicTwinDriver
    if name == "aloha_leader":
        from alpha_gym.baselines.teleop.aloha_leader import AlohaLeaderDriver
        return AlohaLeaderDriver
    raise KeyError(f"unknown teleop driver {name!r}")
