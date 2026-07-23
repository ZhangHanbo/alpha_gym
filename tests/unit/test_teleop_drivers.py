"""Teleop driver registry + Protocol conformance."""

import pytest

from alpha_gym.baselines.teleop import KeyboardDriver, ScriptedReplayDriver, get
from alpha_gym.baselines.teleop.base import TeleopDriver


def test_get_known_drivers():
    assert get("keyboard") is KeyboardDriver
    assert get("scripted_replay") is ScriptedReplayDriver
    with pytest.raises(KeyError):
        get("nonsense_device")


def test_protocol_conformance_keyboard():
    drv = KeyboardDriver(action_dim=8)
    assert isinstance(drv, TeleopDriver)
    assert drv.action_dim == 8
    assert drv.name == "keyboard"


def test_keyboard_no_input_returns_none():
    """When stdin is not a TTY (CI), step() must return None, not crash."""
    drv = KeyboardDriver(action_dim=8)
    drv.start()
    try:
        # No actual key press; step should return None gracefully.
        action = drv.step({"qpos": []})
        assert action is None
    finally:
        drv.stop()


def test_lazy_drivers_not_imported_until_needed():
    """Hardware drivers raise on .start(), but `get(<name>)` should succeed."""
    # spacemouse should be importable as a class, even without pyspacemouse.
    from alpha_gym.baselines.teleop.spacemouse import SpaceMouseDriver
    drv = SpaceMouseDriver()
    assert drv.name == "spacemouse"
