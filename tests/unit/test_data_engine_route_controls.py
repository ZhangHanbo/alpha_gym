"""Controls force one factor at a time and count inconclusive evidence."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.evaluation.route_controls import _View, direct, matches_source
from alpha_gym.data_engine.evaluation.route_evidence import contrast, journal_coverage
from alpha_gym.data_engine.evaluation.route_learning import DIM, SCHEMA, predict
from alpha_gym.data_engine.recording import sha
from alpha_gym.data_engine.util import append


def test_direct_keeps_source_without_mutating_checkpoint():
    weights = np.zeros((DIM, 3))
    weights[-1, 0] = 1
    weights[0, 2] = 2
    model = dict(schema=SCHEMA, arm="rgb", weights=weights.tolist())
    forced = direct(model)
    matrix = np.array([[-0.4, 0.25, 0.05, 0.0], [0.4, 0.21, 0.07, 1.0]])
    a, b = predict(model, matrix), predict(forced, matrix)
    assert a["tool"] == "stage_right" and b["tool"] == "direct_left"
    assert a["xy"] == b["xy"] == [0.4, 0.21]
    assert np.array_equal(model["weights"], weights)
    base = dict(tool=a["tool"], source={"xy": a["xy"]}, target=[0, 0])
    other = dict(base, tool=b["tool"])
    assert matches_source(base, other)
    assert not matches_source(base, dict(other, target=[0, 0.1]))
    assert not matches_source(base, dict(other, source={"xy": [-0.4, 0.25]}))
    assert not matches_source(base, base)


def test_single_reset_and_local_shadow_override_restore_backend_on_error():
    calls = []

    def image(**kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            raise RuntimeError("camera stopped")
        return 8

    backend = SimpleNamespace(getCameraImage=image)
    world = SimpleNamespace(p=backend, control_step=0)
    runtime = SimpleNamespace(
        world=world, render=lambda name: world.p.getCameraImage(shadow=1, lightColor=name)
    )
    view = _View(runtime, {"policy": "fixed"}, False)
    assert view.reset() == {"policy": "fixed"}
    with pytest.raises(RuntimeError, match="unconsumed"):
        view.reset()
    assert view.render("blue") == 8 and world.p is backend
    with pytest.raises(RuntimeError, match="camera stopped"):
        view.render("blue")
    assert world.p is backend
    assert calls == [dict(shadow=0, lightColor="blue")] * 2
    assert _View(runtime, {}, True).render("blue") == 8 and calls[-1]["shadow"] == 1


def test_paired_differences_include_unknown_results():
    a = [dict(key=i, status="observed", success=v) for i, v in enumerate([1, 0, 1, 0, 1])]
    b = [dict(key=i, status="observed", success=v) for i, v in enumerate([0, 1, 1, 0, 1])]
    b[-1]["status"] = "error"
    assert contrast(a, b) == dict(wins=1, losses=1, both=1, neither=1, unknown=1)
    with pytest.raises(ValueError, match="Nonmatched"):
        contrast(a, b[::-1])


def test_errors_retain_preceding_safety_and_pending_command(tmp_path):
    path = tmp_path / "a-b.jsonl"
    append(path, dict(step=0, command=[0] * 18))
    append(path, dict(step=1, safety=True))
    append(path, dict(step=1, command=[0] * 18))
    r = dict(key="a", arm="b", trace=sha(path), status="error")
    assert journal_coverage(tmp_path, [r]) == dict(commands=2, observations=1, unknown=1, unsafe=1)
    append(path, dict(step=2, safety=False))
    with pytest.raises(ValueError, match="Changed native"):
        journal_coverage(tmp_path, [r])
