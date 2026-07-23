"""Domain-randomization dispatch tests."""

import pytest

from alpha_gym.simulations import domain_randomization as dr


class _Backend:
    name = "test"

    def __init__(self):
        self.called = []

    def _dr_lighting_intensity(self, params):
        self.called.append(("lighting_intensity", params))


def test_unknown_key_raises():
    with pytest.raises(NotImplementedError, match="Unknown DR keys"):
        dr.apply(_Backend(), {"this_axis_does_not_exist": 1.0})


def test_known_key_without_handler_raises_with_handler_name():
    backend = _Backend()
    with pytest.raises(NotImplementedError, match="_dr_object_color"):
        dr.apply(backend, {"object_color": (1.0, 0.0, 0.0)})


def test_handler_invoked_with_params():
    backend = _Backend()
    dr.apply(backend, {"lighting_intensity": 0.5})
    assert backend.called == [("lighting_intensity", 0.5)]


def test_non_mapping_spec_raises():
    with pytest.raises(TypeError):
        dr.apply(_Backend(), [1, 2, 3])  # type: ignore[arg-type]
