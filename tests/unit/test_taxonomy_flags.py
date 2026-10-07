"""Validate the taxonomy flag vocabulary on every registered TaskSpec."""

import pytest

from alpha_gym.benchmarks import get, list_tasks
from alpha_gym.benchmarks._spec import (
    BIMANUALS,
    CONTACT_RICHNESSES,
    DIRECTIONS,
    GENERALIZATION_AXES,
    LANGUAGE_CONDITIONEDS,
    MOBILE_BASES,
    PREHENSILES,
    TIERS,
)


def test_all_known_axis_values_are_strings():
    for axis in (
        DIRECTIONS,
        TIERS,
        CONTACT_RICHNESSES,
        PREHENSILES,
        LANGUAGE_CONDITIONEDS,
        MOBILE_BASES,
        BIMANUALS,
        GENERALIZATION_AXES,
    ):
        for v in axis:
            assert isinstance(v, str)


@pytest.mark.parametrize("task_id", list_tasks())
def test_every_spec_has_legal_taxonomy_values(task_id):
    s = get(task_id)
    assert s.direction in DIRECTIONS
    assert s.tier in TIERS
    if s.contact_richness is not None:
        assert s.contact_richness in CONTACT_RICHNESSES
    if s.prehensile is not None:
        assert s.prehensile in PREHENSILES
    assert s.language_conditioned in LANGUAGE_CONDITIONEDS
    assert s.mobile_base in MOBILE_BASES
    assert s.bimanual in BIMANUALS
    for axis in s.generalization_axes:
        assert axis in GENERALIZATION_AXES, f"unknown generalization axis: {axis}"


def test_long_horizon_tier_consistency():
    """If direction='long_horizon', tier must also be 'long_horizon'."""
    for tid in list_tasks():
        s = get(tid)
        if s.direction == "long_horizon":
            assert s.tier == "long_horizon", f"{tid}: long_horizon direction with non-long_horizon tier"
