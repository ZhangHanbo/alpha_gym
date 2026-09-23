import pytest

from alpha_gym.baselines.teleop import ScriptedReplayDriver, get


def test_replay_is_retained():
    assert get("scripted_replay") is ScriptedReplayDriver


@pytest.mark.parametrize("name", ["keyboard", "gello", "quest3", "spacemouse", "aloha_leader"])
def test_unimplemented_hardware_drivers_are_removed(name):
    with pytest.raises(KeyError):
        get(name)
