"""Synthetic falsification tests for the development route study. No simulator or run files needed."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.cases import route_cohort as cohort
from alpha_gym.data_engine.evaluation import route_acquisition as acquisition
from alpha_gym.data_engine.evaluation import route_analysis as analysis
from alpha_gym.data_engine.evaluation import route_execution as execution
from alpha_gym.data_engine.evaluation import route_study as study
from alpha_gym.data_engine.recording import sha
from alpha_gym.data_engine.util import append, digest, write

LEFT = dict(tool="direct_left", source=dict(xy=[-0.3, 0.2]))
RIGHT = dict(tool="stage_right", source=dict(xy=[0.3, 0.2]))
ABSENT = dict(tool="abstain")


def test_geometry_excludes_same_family_but_checks_other_families_in_both_splits():
    pytest.importorskip("scipy")
    families = [cohort.TRAIN[0], cohort.TRAIN[0], cohort.TRAIN[1], cohort.DEV[0]]
    schedule = [dict(key=k, family=f) for k, f in enumerate(families)]
    grid = np.column_stack((np.zeros(9), np.arange(9) / 10))
    refs = {"old": grid - [0.2, 0]}
    positions = {0: grid, 1: grid[::-1], 2: grid + [0.2, 0], 3: grid + [0.4, 0]}
    clean = cohort.geometry(schedule, positions, refs)
    assert clean["passed"] and clean["historical_pairs"] == 4 and clean["family_pairs"] == 5
    for index in (2, 3):
        collision = cohort.geometry(schedule, {**positions, index: grid[::-1] + [0.05, 0]}, refs)
        assert not collision["passed"]
        assert collision["nearest_family"][0] == pytest.approx(0.05)
    assert not cohort.geometry(schedule, positions, {"prior": grid[::-1]})["passed"]
    with pytest.raises(ValueError, match="Missing geometry"):
        cohort.geometry(schedule, {0: grid}, refs)
    with pytest.raises(ValueError, match="Invalid scene"):
        cohort.geometry(schedule, {**positions, 0: grid[:-1]}, refs)


def test_acquisition_rejects_resealed_missing_rows_and_bad_pins(tmp_path, monkeypatch):
    schedule = [dict(key="a"), dict(key="b")]
    monkeypatch.setattr(acquisition, "assignments", lambda: schedule)
    monkeypatch.setattr(acquisition, "code_pins", lambda: {"version": 1})
    plan = dict(schedule=schedule, geometry=dict(passed=True))
    write(tmp_path / "assignment.json", plan)
    data = dict(
        assignment=digest(plan),
        geometry=plan["geometry"],
        environment=acquisition.code_pins(),
        errors=[],
        rows=[dict(**row, status="observed") for row in schedule],
    )
    path = tmp_path / "acquisition/private.json"
    write(path, data)
    assert acquisition.load_acquisition(tmp_path, digest(data)) == (plan, data["rows"])
    with pytest.raises(ValueError, match="digest"):
        acquisition.load_acquisition(tmp_path, "0" * 64)
    for change in (dict(rows=data["rows"][:1]), dict(environment={}), dict(geometry=dict(passed=False))):
        edited = {**data, **change}
        write(path, edited)
        with pytest.raises(ValueError, match="inventory"):
            acquisition.load_acquisition(tmp_path, digest(edited))


def test_replaced_rgb_and_unsupported_formats_are_detected(tmp_path):
    frame = np.zeros((288, 384, 3), dtype=np.uint8)
    pin = acquisition.image_pin(frame)
    frame[-1, -1, 0] = 1
    np.save(tmp_path / "frame.npy", frame)
    with pytest.raises(ValueError, match="differs"):
        acquisition.image(tmp_path / "frame.npy", pin)
    with pytest.raises(ValueError, match="format"):
        acquisition.image_pin(frame.astype(float))


def _models():
    return [dict(arm=a, seed=s, cost=dict(samples=4, updates=200)) for a in cohort.ARMS for s in cohort.SEEDS]


def test_training_support_and_budget_are_checked_before_scoring():
    labels = [LEFT, RIGHT, LEFT, RIGHT, ABSENT]
    groups = [*cohort.TRAIN, cohort.TRAIN[0]]
    assert study.support(labels, groups) == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="scheduled training family"):
        study.support(labels[:3], groups[:3])
    for unsupported in ([LEFT, RIGHT, LEFT, ABSENT], [LEFT] * 4):
        with pytest.raises(ValueError, match="visible training labels"):
            study.support(unsupported, cohort.TRAIN)
    models = _models()
    study.check_models(models)
    with pytest.raises(ValueError, match="Unbalanced"):
        study.check_models(models[:-1] + [models[0]])
    models[-1]["cost"]["updates"] -= 1
    with pytest.raises(ValueError, match="cost mismatch"):
        study.check_models(models)


def test_predictions_require_one_teacher_and_every_model_once(tmp_path, monkeypatch):
    models = _models()
    schedule = [dict(key="a", split="train"), dict(key="b", split="development")]
    frozen = dict(models=models)
    monkeypatch.setattr(study, "load_models", lambda *_: (dict(schedule=schedule), [], frozen, []))
    choices = [dict(key="b", arm=m["arm"], seed=m["seed"]) for m in models]
    teacher = dict(key="b", arm="teacher", seed=None)
    for changed in (choices, choices + [teacher, teacher], choices[1:] + [choices[1], teacher]):
        artifact = dict(frozen="synthetic", choices=changed)
        write(tmp_path / "predictions/choices.json", artifact)
        with pytest.raises(ValueError, match="development prediction"):
            study.load_choices(tmp_path, digest(artifact))


def test_live_policy_substitution_stops_before_dispatch(monkeypatch, tmp_path):
    frame = np.zeros((288, 384, 3), dtype=np.uint8)
    runtime = SimpleNamespace(
        reset=lambda: dict(policy={}),
        render=lambda name: SimpleNamespace(rgb=frame),
        step=lambda _: pytest.fail("dispatched a mismatched prediction"),
    )
    monkeypatch.setattr(execution, "check_reset", lambda *args: dict(state="reset"))
    monkeypatch.setattr(execution, "policy", lambda *_: RIGHT)
    audit = dict(state="reset", rgb=acquisition.image_pin(frame))
    with pytest.raises(ValueError, match="Live decision"):
        execution._rollout(runtime, {}, audit, None, LEFT, tmp_path / "journal")


def test_execution_schedule_and_resealed_trace_contradictions(tmp_path):
    schedule = [dict(key=key, split="development") for key in ("a", "b")]
    results = []
    for arm in execution.POLICIES:
        path = tmp_path / f"a-{arm}.jsonl"
        append(path, dict(command=[0] * 18, step=0))
        append(
            path,
            dict(
                step=1,
                terminated=True,
                truncated=False,
                success=True,
                ordered=True,
                safety=False,
                failure=None,
            ),
        )
        results.append(
            dict(
                key="a",
                arm=arm,
                status="observed",
                steps=1,
                safety=False,
                success=True,
                native_success=True,
                terminated=True,
                truncated=False,
                ordered=True,
                failure=None,
                trace=sha(path),
            )
        )
    execution.validate_results(schedule, results, tmp_path, True)
    with pytest.raises(ValueError, match="schedule"):
        execution.validate_results(schedule, results, tmp_path, False)
    analysis._check_trace(tmp_path, results[0])
    with pytest.raises(ValueError, match="Contradictory"):
        analysis._check_trace(tmp_path, dict(results[0], success=False))
    with pytest.raises(ValueError, match="Final state"):
        analysis._check_trace(tmp_path, dict(results[0], native_success=False))
    first = results[0]
    path = tmp_path / f"a-{first['arm']}.jsonl"
    append(path, dict(command=[0] * 18, step=1))
    with pytest.raises(ValueError, match="journal changed"):
        execution.validate_results(schedule, results, tmp_path, True)
    first["trace"] = sha(path)
    execution.validate_results(schedule, results, tmp_path, True)
    with pytest.raises(ValueError, match="Extra commands"):
        analysis._check_trace(tmp_path, first)
    with pytest.raises(ValueError, match="boundary"):
        analysis._check_trace(tmp_path, dict(first, steps=2))


def test_ambiguous_object_and_abstentions_cannot_be_counted_as_hits_or_stable_shams():
    row = dict(route="direct_left", target=0)
    reset = dict(xy=[[-0.3, 0.2], [-0.299, 0.2]])
    hit = analysis.assess(row, reset, LEFT)
    assert hit["route_hit"] and not hit["target_hit"] and hit["selected"] is None
    with pytest.raises(ValueError, match="Invalid predicted"):
        analysis.assess(row, reset, dict(LEFT, source=dict(xy=[float("nan"), 0])))
    records = [
        dict(**row, parent=1, condition=c, **analysis.assess(row, reset, ABSENT)) for c in cohort.CONDITIONS
    ]
    scores = analysis.paired(records)
    assert scores["n"] == 3 and scores["hits"] == scores["both"] == scores["sham_stable"] == 0
    with pytest.raises(ValueError, match="Incomplete"):
        analysis.paired(records[:2])
    with pytest.raises(ValueError, match="Duplicate"):
        analysis.paired([*records, records[0]])


def test_paired_rates_weight_families_equally_and_do_not_pool_seeds_or_teacher():
    schedule, audits, labels, choices = [], [], [], []
    # One development family has twice as many parents. Only the smaller one succeeds.
    for parent, family in enumerate((cohort.TRAIN[0], cohort.DEV[0], cohort.DEV[1], cohort.DEV[1])):
        for condition in cohort.CONDITIONS:
            key = f"{parent}-{condition}"
            answer = RIGHT if condition == "swap" else LEFT
            schedule.append(
                dict(
                    key=key,
                    family=family,
                    parent=parent,
                    condition=condition,
                    split="development" if parent else "train",
                    route=answer["tool"],
                    target=int(condition == "swap"),
                )
            )
            audits.append(dict(key=key, xy=[LEFT["source"]["xy"], RIGHT["source"]["xy"]]))
            if not parent:
                labels.append(answer)
                continue
            choices.append(dict(key=key, arm="teacher", seed=None, decision=answer))
            for model in _models():
                learns = parent == 1 and (model["arm"] == "rgb" or model["seed"] == cohort.SEEDS[0])
                choices.append(dict(key=key, **model, decision=answer if learns else ABSENT))
    training, scores, _ = analysis._decisions(dict(schedule=schedule), audits, labels, choices)
    assert training["parents"] == training["both"] == 1
    assert scores["teacher"]["pair_rate"] == 1 and len(scores["teacher"]["per_seed"]) == 1
    assert scores["rgb"]["pair_rate"] == 0.5 and len(scores["rgb"]["per_seed"]) == 5
    assert scores["rgb"]["per_seed"][0]["total"]["parents"] == 3
    for control in ("constant", "no_size"):
        assert scores[control]["pair_rate"] == pytest.approx(0.1)


def test_execution_bounds_keep_unknowns_in_denominator_and_reject_swapped_decisions():
    by_case, results = {}, []
    for arm in execution.POLICIES:
        seed = None if arm == "teacher" else cohort.SEEDS[0]
        for key in ("hit", "failure", "missing"):
            by_case[key, arm, seed] = dict(decision=key, correct=True, family=cohort.DEV[0])
            results.append(
                dict(
                    key=key,
                    arm=arm,
                    decision=key,
                    success=key == "hit",
                    status="error" if key == "missing" else "observed",
                    failure="collision" if key == "failure" else None,
                    safety=key == "failure",
                )
            )
    for score in analysis.dynamics(results, by_case).values():
        assert score["n"] == 3 and score["errors"] == score["completed"] == score["safety_events"] == 1
        assert score["possible_rate"] == pytest.approx([1 / 3, 2 / 3])
        assert score["failed_after_correct"] == {"collision": 1}
    results[0]["decision"] = "replaced"
    with pytest.raises(ValueError, match="Decision substitution"):
        analysis.dynamics(results, by_case)
