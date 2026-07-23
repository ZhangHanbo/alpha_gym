"""Teleoperation drivers + recording loop.

A `TeleopDriver` exposes a uniform protocol — `start()`, `step(obs)`, `stop()` —
across hardware (keyboard, SpaceMouse, Quest 3, GELLO, ALOHA leader,
kinematic glove) and the synthetic ScriptedReplayDriver for testing.

Public API:
    from alpha_gym.baselines.teleop import KeyboardDriver, ScriptedReplayDriver, record_episode
"""

from alpha_gym.baselines.teleop.base import TeleopDriver
from alpha_gym.baselines.teleop.keyboard import KeyboardDriver
from alpha_gym.baselines.teleop.scripted_replay import ScriptedReplayDriver
from alpha_gym.baselines.teleop.recorder import record_episode

__all__ = [
    "TeleopDriver",
    "KeyboardDriver",
    "ScriptedReplayDriver",
    "record_episode",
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
