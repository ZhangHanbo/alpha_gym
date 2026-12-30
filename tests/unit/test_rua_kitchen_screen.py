"""A lost native reset is distinct from a policy failure or a protected case."""

from __future__ import annotations

from copy import deepcopy

import pytest

from alpha_gym.data_engine.cases import frozen_kitchens, validate
from alpha_gym.data_engine.planning.optimization import rank
from alpha_gym.data_engine.tasks.kitchen_screen import (
    _failure,
    attempts,
    first_trial,
    kitchen_groups,
    production_exhaustion,
    reserve,
    screened_row,
    with_losses,
)
from alpha_gym.data_engine.tasks.manifest import _kitchens, _record
from alpha_gym.data_engine.tasks.production import production_row
from alpha_gym.data_engine.util import write

REF = "robocasa365/TurnOnBlender"
OPTIONS = dict(profile="robot_rgbd", toolset="skills")


def _row(i=17):
    return deepcopy(_record(REF, i, "train"))


def test_native_exhaustion_counts_once_without_a_replacement_or_teacher(tmp_path):
    from alpha_gym.data_engine.rua.slots import _collect, _summary

    row = production_row(REF, 9903)
    profile = "benchmark_rgb"
    run = dict(identity="frozen", profile=profile)
    folder = tmp_path / "000009903"
    public = folder / "rollout-0"
    public.mkdir(parents=True)
    metadata = dict(row=row, phase="collection", profile=profile, toolset="skills", producer="agent")
    write(public / "metadata.json", metadata)
    loss = dict(_failure(row, profile), phase="collection")
    assert production_exhaustion(row, profile, loss)
    write(public / "failure.json", loss)
    legacy = _summary(folder, _collect(folder, run, row, retries=1))
    assert legacy["infrastructure"] and legacy["status"] == "error"
    write(public / "failure.json", dict(loss, status="reset_exhausted"))
    summary = _summary(folder, _collect(folder, run, row, retries=3))
    assert summary["status"] == "reset_exhausted" and summary["steps"] == summary["retries"] == 0
    assert summary["reset"] is None and summary["teacher_status"] == "not_run"
    assert not any(summary[k] for k in ("accepted", "success", "teacher_success", "infrastructure"))
    assert list(folder.iterdir()) == [public]
    write(public / "metadata.json", dict(metadata, profile="robot_rgbd"))
    with pytest.raises(ValueError, match="receipt"):
        _collect(folder, run, row, retries=1)
    write(public / "metadata.json", metadata)
    (public / "observations.jsonl").touch()
    with pytest.raises(ValueError, match="Unexpected evidence"):
        _collect(folder, run, row, retries=1)


@pytest.mark.parametrize(
    "changes",
    [
        {"phase": "validation"},
        {"before_reset": False},
        {"before_reset": 1},
        {"reason": "Some other RuntimeError"},
        {"success": True},
        {"error_type": "TimeoutError"},
        {"profile": "robot_rgbd"},
    ],
)
def test_other_failures_stay_visible_as_infrastructure(changes):
    row = production_row(REF, 9903)
    profile = "benchmark_rgb"
    failure = dict(_failure(row, profile), phase="collection")
    assert not production_exhaustion(row, profile, dict(failure, **changes))
    assert not production_exhaustion(dict(row, track="test"), profile, failure)
    assert not production_exhaustion(dict(row, role="search"), profile, failure)


def _lost(row, folder, **kw):
    folder.mkdir(parents=True)
    write(folder / "metadata.json", dict(row=row, producer="agent", **kw))
    result = _failure(row, kw["profile"])
    write(folder / "failure.json", result)
    return result


def test_bounded_reserves_stay_in_training_population_and_keep_roles():
    fit, held, other = kitchen_groups("TurnOnBlender")
    assert not set(dict(other)) & (set(dict(fit)) | set(dict(held)))
    seeds = set()
    for i in range(4, 24):
        row = _row(i)
        layouts = set()
        for number in (1, 2, 3, 4):
            actual = reserve(row, number)
            case = validate(actual)
            if number <= 2:
                assert case.options == row["case"]["options"]
            else:
                pair = (case.options["layout_id"], case.options["style_id"])
                assert pair in _kitchens("TurnOnBlender", False)
                assert pair not in _kitchens("TurnOnBlender", True)
                assert pair[0] not in layouts
            layouts.add(case.options["layout_id"])
            assert case.seed not in frozen_kitchens() | seeds
            assert 2_012_000_000 <= case.seed < 2_013_000_000
            seeds.add(case.seed)
            assert actual["ordinal"] == i and actual["role"] == row["role"]
            actual["case"]["seed"] += 1
            with pytest.raises(ValueError):
                validate(actual)
    assert len(seeds) == 80


@pytest.mark.parametrize("number", [0, 5, True, -1, 1.0])
def test_out_of_bounds_draw(number):
    with pytest.raises(ValueError):
        reserve(_row(), number)


@pytest.mark.parametrize("index", [0, 3, 24, 27, 28])
def test_no_pilot_test_or_production_resampling(index):
    with pytest.raises(ValueError):
        reserve(_row(index), 1)


def test_loss_receipt_required_and_conservative_denominator(tmp_path):
    row = _row()

    def run(current, folder, **options):
        if "kitchen_draw" in current:
            return {"success": True}
        return _lost(current, folder, **options)

    actual, result, losses = first_trial(row, tmp_path, run, **OPTIONS)
    assert actual == reserve(row, 1) and result["success"]
    record = dict(case=actual["id"], success=True, qualified=True, reset="native", group="kitchen")
    trial = with_losses(record, losses)
    assert screened_row(row, trial, root=tmp_path, **OPTIONS) == actual
    assert rank({"a": list(attempts([trial]))})[0]["trials"] == 2
    assert rank({"a": list(attempts([trial]))})[0]["wins"] == 1
    with pytest.raises(ValueError):
        screened_row(row, record)
    tampered = deepcopy(trial)
    tampered["reset_losses"][0]["seed"] += 1
    with pytest.raises(ValueError):
        screened_row(row, tampered)
    folder = tmp_path / "episodes" / row["id"] / "00"
    (folder / "audit.json").write_text("{}")
    with pytest.raises(ValueError, match="Unexpected evidence"):
        screened_row(row, trial, root=tmp_path, **OPTIONS)
    (folder / "audit.json").unlink()
    (folder / "failure.json").write_text("{}")
    with pytest.raises(ValueError, match="Invalid kitchen"):
        screened_row(row, trial, root=tmp_path, **OPTIONS)


@pytest.mark.parametrize(
    "changes",
    [
        {"reason": "Other runtime error"},
        {"before_reset": False},
        {"success": True},
        {"error_type": "PhysicsClockError"},
        {"phase": "search"},
    ],
)
def test_only_exact_native_pre_observation_failure_can_use_reserve(tmp_path, changes):
    row = _row()
    failure = dict(_failure(row, "robot_rgbd"), **changes)
    assert first_trial(row, tmp_path, lambda *a, **kw: failure, **OPTIONS) == (row, failure, [])


def test_exhaustion_preserves_all_five_losses(tmp_path):
    with pytest.raises(ValueError, match="initialization exhausted"):
        first_trial(_row(), tmp_path, _lost, **OPTIONS)
    assert len(list(tmp_path.rglob("failure.json"))) == 5
