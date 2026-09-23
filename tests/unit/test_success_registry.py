"""Runtime success flags retain explicit error semantics."""

import numpy as np
import pytest

from alpha_gym.benchmarks import success_registry as sr


@pytest.mark.parametrize(
    "value, expected", [(False, False), (True, True), (0, False), (np.array([True]), True)]
)
def test_native_success(value, expected):
    assert sr.evaluate("native_success", {}, {"success": value}, {}) is expected


def test_missing_success_is_configuration_error():
    with pytest.raises(sr.MissingSuccessInputError):
        sr.evaluate("native_success", {}, {}, {})


def test_non_scalar_success_is_configuration_error():
    with pytest.raises(sr.MissingSuccessInputError):
        sr.evaluate("native_success", {}, {"success": [True, False]}, {})


def test_removed_predicate_is_not_a_valid_benchmark():
    with pytest.raises(sr.UnknownSuccessPredicateError):
        sr.evaluate("door_open_threshold", {}, {}, {})


def test_predicate_bug_is_not_counted_as_task_failure(monkeypatch):
    def boom(obs, info, extras):
        raise RuntimeError("bad inputs")

    monkeypatch.setitem(sr.REGISTRY, "test.boom", boom)
    with pytest.raises(sr.SuccessPredicateError) as exc:
        sr.evaluate("test.boom", {}, {}, {})
    assert isinstance(exc.value.__cause__, RuntimeError)
