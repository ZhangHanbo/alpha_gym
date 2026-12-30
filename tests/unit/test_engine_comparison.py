"""Diagnostic pair eligibility and accounting without simulators or Arrow."""

import pytest

from alpha_gym.data_engine.cases import build_manifest
from alpha_gym.data_engine.evaluation.comparison import compare
from alpha_gym.data_engine.util import digest, read, write
from tests.unit.test_data_engine import _trace


def _timed(path, seconds=4):
    _trace(path)
    data = read(path / "result.json")
    del data["digest"]
    data["elapsed_s"] = seconds
    write(path / "result.json", dict(data, digest=digest(data)))


def test_exact_diagnostic_pairs_and_missing_manifest_cases(tmp_path):
    a, b = tmp_path / "v1", tmp_path / "v2"
    _trace(a)
    _timed(b)
    assert compare(a, b)["exclusions"] == {"untimed": 1}
    report = compare([a], b, baseline_times={"03-000": 8}, manifest=build_manifest("pilot"))
    assert report["population"] == 40 and report["exclusions"] == {"missing_or_unverified": 39}
    paired = report["paired"]
    assert paired["paired"] == 1 and paired["wins_per_hour_ratio"] == 2
    assert paired["baseline"]["steps"] == 1 and paired["v2"]["verified_native_wins"] == 1
    assert report["groups"]["behavior_1k"]["wins_per_hour_ratio"] is None
    case = next(c for c in report["cases"] if c["case"] == "03-000")
    assert (case["baseline_timer_source"], case["v2_timer_source"]) == ("external", "sealed")
    assert (
        compare(a, b, baseline_times={"03-000": 4}, candidate_times={"03-000": 8})["paired"][
            "wins_per_hour_ratio"
        ]
        == 0.5
    )


def test_uncertain_damaged_and_duplicate_are_never_wins(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _timed(a)
    _trace(b, interrupted=True)
    assert compare(a, b)["exclusions"] == {"uncertain_dispatch": 1}
    with pytest.raises(ValueError, match="Duplicate case"):
        compare([a, b], a)
    for invalid in [0, False, -1, float("inf")]:
        with pytest.raises(ValueError):
            compare(a, b, candidate_times={"03-000": invalid})
    with pytest.raises(ValueError, match="outside"):
        compare(a, b, manifest={"records": []})


@pytest.mark.parametrize(
    "key,value,reason",
    [
        ("role", "test_scene", "protected_split"),
        ("phase", "branch", "not_diagnostic"),
        ("reset", "other", "different_initial_state_or_profile"),
        ("layout", "other", "different_layout"),
    ],
)
def test_reject_noncomparable_trials(tmp_path, key, value, reason, monkeypatch):
    from alpha_gym.data_engine.evaluation import comparison

    a, b = tmp_path / "a", tmp_path / "b"
    _timed(a)
    _timed(b)
    original = comparison._attempt

    def changed(folder):
        row, events = original(folder)
        if folder == b:
            row[key] = value
        return row, events

    monkeypatch.setattr(comparison, "_attempt", changed)
    result = compare(a, b)
    assert result["exclusions"] == {reason: 1} and not result["paired"]["paired"]
