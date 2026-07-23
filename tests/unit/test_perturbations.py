"""COLOSSEUM perturbation suite unit tests."""

import pytest

from alpha_gym.simulations.domain_randomization import KNOWN_KEYS
from alpha_gym.benchmarks.evaluation.perturbations import (
    COLOSSEUM_AXES,
    axis_by_key,
    multi_axis_combined,
    nominal_spec,
    single_axis_sweep,
)


def test_fourteen_axes():
    assert len(COLOSSEUM_AXES) == 14


def test_each_axis_has_three_levels():
    for ax in COLOSSEUM_AXES:
        assert len(ax.levels) == 3, f"{ax.key}: expected 3 levels (nominal, mid, severe)"


def test_axis_by_key_lookup():
    ax = axis_by_key("lighting_intensity")
    assert ax.key == "lighting_intensity"
    with pytest.raises(KeyError):
        axis_by_key("nonsense")


def test_every_axis_key_is_known_dr_key():
    for ax in COLOSSEUM_AXES:
        assert ax.key in KNOWN_KEYS, f"{ax.key} missing from domain_randomization.KNOWN_KEYS"


def test_single_sweep_yields_per_axis_specs():
    sweep = single_axis_sweep(levels=(1, 2))
    # 14 axes × 2 non-nominal levels = 28 specs
    assert len(sweep) == 14 * 2
    labels = [label for label, _ in sweep]
    assert all(label.startswith("single:") for label in labels)
    # Each spec touches exactly one DR key
    for label, spec in sweep:
        assert len(spec) == 1


def test_multi_combined_uses_all_axes():
    label, spec = multi_axis_combined(level=1)
    assert label == "multi:level1"
    assert set(spec.keys()) == {ax.key for ax in COLOSSEUM_AXES}


def test_nominal_spec_uses_level_zero():
    label, spec = nominal_spec()
    assert label == "nominal"
    for ax in COLOSSEUM_AXES:
        assert spec[ax.key] == ax.levels[0]
