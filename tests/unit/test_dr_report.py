"""DR dispatch: skip-mode reporting, DRSkip recording, label rendering.

(Raise-mode behavior is covered by test_dr_dispatch.py and unchanged.)
"""

import pytest

from alpha_gym.simulations.domain_randomization import DRReport, DRSkip, apply


class _Backend:
    name = "fake"

    def _dr_lighting_intensity(self, params):
        self.lighting = params

    def _dr_table_height(self, params):
        raise DRSkip("no table in this env")


def test_skip_mode_records_missing_handler():
    report = apply(_Backend(), {"object_mass": 1.5}, on_missing="skip")
    assert report.applied == []
    assert report.skipped == [("object_mass", "no handler")]


def test_drskip_recorded_not_raised():
    report = apply(
        _Backend(),
        {"lighting_intensity": 0.5, "table_height": -0.03},
        on_missing="skip",
    )
    assert report.applied == ["lighting_intensity"]
    assert report.skipped == [("table_height", "no table in this env")]


def test_raise_mode_still_raises_on_missing_handler():
    with pytest.raises(NotImplementedError, match="_dr_object_mass"):
        apply(_Backend(), {"object_mass": 1.5}, on_missing="raise")


def test_unknown_key_always_raises():
    with pytest.raises(NotImplementedError, match="Unknown DR keys"):
        apply(_Backend(), {"gravity_direction": 1}, on_missing="skip")


def test_as_labels_csv_friendly():
    report = DRReport(
        backend="fake",
        applied=["a", "b"],
        skipped=[("x", "why"), ("y", "reason")],
    )
    assert report.as_labels() == ("a,b", "x:why;y:reason")


def test_invalid_on_missing_rejected():
    with pytest.raises(ValueError, match="on_missing"):
        apply(_Backend(), {}, on_missing="ignore")
