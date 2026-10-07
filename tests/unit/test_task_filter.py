"""--filter taxonomy filtering."""

import pytest

from alpha_gym.benchmarks import list_tasks
from alpha_gym.benchmarks.evaluation.runner import filter_tasks


def test_no_filter_passthrough():
    tasks = list_tasks()
    assert filter_tasks(tasks, None) == tasks
    assert filter_tasks(tasks, "") == tasks


def test_direction_filter():
    out = filter_tasks(list_tasks(), "direction=long_horizon")
    assert out and all(t.startswith("long_horizon.") for t in out)


def test_and_semantics():
    out = filter_tasks(list_tasks(), "direction=object_centric,embodiment_name=dual_franka")
    assert "object_centric.causal_dual_franka_v1" in out
    assert all(t.startswith("object_centric.") for t in out)


def test_generalization_axes_membership():
    all_tasks = list_tasks()
    out = filter_tasks(all_tasks, "generalization_axes=object")
    from alpha_gym.benchmarks import get

    for t in out:
        assert "object" in tuple(get(t).generalization_axes)


def test_unknown_key_rejected():
    with pytest.raises(ValueError, match="unknown filter key"):
        filter_tasks(list_tasks(), "flavour=spicy")


def test_bad_clause_rejected():
    with pytest.raises(ValueError, match="expected key=value"):
        filter_tasks(list_tasks(), "direction")
