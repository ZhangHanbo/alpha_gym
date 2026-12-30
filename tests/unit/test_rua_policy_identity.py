"""A public lock covers the actual adapter and its perception and motion helpers."""

from pathlib import Path

import pytest

from alpha_gym.data_engine.planning.backtracking import implementation


@pytest.mark.parametrize(
    "ref,module",
    [
        ("robocasa365/OpenOven", "kitchen_pull"),
        ("robocasa365/TurnSinkSpout", "kitchen_doors"),
        ("libero_classic/libero_goal/8@service", "service_rgb"),
        ("libero_classic/libero_goal/8@service", "service_weights"),
        ("libero_pro/libero_object_lan/0", "grocery_wrist"),
        ("behavior_1k/turning_on_radio", "r1pro_stereo"),
    ],
)
def test_changed_adapter_invalidates_the_program_identity(monkeypatch, ref, module):
    original = implementation(ref)
    read = Path.read_text

    def changed(path, *args, **kwargs):
        text = read(path, *args, **kwargs)
        if path.parent.name == "adapters" and path.stem == module:
            return text + "\nPOLICY_CHANGE = 1\n"
        return text

    monkeypatch.setattr(Path, "read_text", changed)
    assert original != implementation(ref)
