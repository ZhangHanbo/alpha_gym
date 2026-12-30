"""Synthetic accounting examples only. No policy outcomes are measured here."""

from copy import deepcopy

import pytest

from alpha_gym.data_engine.cases import ROLES, example
from alpha_gym.data_engine.evaluation.paired import ARMS, PINS, analyze, schedule
from alpha_gym.data_engine.util import digest


def _input(tasks=(0, 3, 5)):
    return dict(
        tasks=list(tasks),
        seeds=list(range(5)),
        pins={k: digest(k) for k in PINS},
        policies={a: {str(i): digest([a, i]) for i in range(5)} for a in ARMS},
        resets={example(t, i)["id"]: digest([t, i]) for t in tasks for i in ROLES["research_test"]},
    )


def _outcome(plan, i, status):
    return dict(plan["slots"][i], plan=plan["digest"], evidence=digest(i), status=status)


def test_equal_parent_sensitivity_and_permutation():
    plan = schedule(_input())
    rows = [
        _outcome(
            plan, i, "success" if slot["arm"] == "tool" and slot["case"].startswith("00-") else "failure"
        )
        for i, slot in enumerate(plan["slots"])
    ]
    score = analyze(plan, rows, expected_digest=plan["digest"])
    assert score == analyze(plan, reversed(rows), expected_digest=plan["digest"])
    incomplete = analyze(plan, rows[1:], expected_digest=plan["digest"])
    assert incomplete["exploratory_parent_percentiles"] is None
    assert score["complete"] and score["scheduled"] == score["observed"] == 180
    assert len(score["by_parent"]) == 2
    assert score["effects"]["tool_minus_native"] == dict(difference=0.5, bounds=[0.5, 0.5])
    assert score["effects"]["tool_minus_duration"]["difference"] == 0.5
    assert score["arms"]["tool"]["observed_only"] == 0.5
    assert sorted(score["leave_one_out"].values()) == [0, 1]
    assert score["exploratory_parent_percentiles"] == [0, 1]
    assert len(score["by_seed"]) == 5
    assert score["by_seed"]["1"]["arms"]["native"]["scheduled"] == 12


def test_censoring_is_visible_at_both_extremes():
    plan = schedule(_input((0,)))
    records = [_outcome(plan, i, s) for i, s in enumerate(("failure", "success", "aborted", "error"))]
    score = analyze(plan, records, expected_digest=plan["digest"])
    assert score["scheduled"] == 60 and score["observed"] == 2 and not score["complete"]
    assert score["effects"]["tool_minus_native"]["difference"] == 0.05
    assert score["effects"]["tool_minus_native"]["bounds"] == pytest.approx([-0.9, 1])
    assert score["arms"]["native"]["counts"] == {"failure": 1, "error": 1, "missing": 18}
    assert score["arms"]["tool"]["observed_only"] == 1
    assert score["arms"]["duration"]["observed_only"] is None
    assert score["by_seed"]["1"]["effects"]["tool_minus_native"]["difference"] == 0
    assert score["by_seed"]["0"]["effects"]["tool_minus_native"]["difference"] == 0.25
    assert score["leave_one_out"] is score["exploratory_parent_percentiles"] is None
    empty = analyze(plan, [], expected_digest=plan["digest"])
    assert empty["observed"] == 0
    assert empty["effects"]["tool_minus_native"]["bounds"] == [-1, 1]


@pytest.mark.parametrize("field", ["plan", "policy", "reset", "case", "arm", "seed", "status", "evidence"])
def test_invalid_outcomes(field):
    plan = schedule(_input())
    record = _outcome(plan, 0, "success")
    record[field] = {"seed": False, "status": "retry", "evidence": None}.get(field, digest("changed"))
    with pytest.raises(ValueError):
        analyze(plan, [record], expected_digest=plan["digest"])


def test_external_pin_canonical_schedule_and_duplicate_detection():
    plan = schedule(_input())
    first = _outcome(plan, 0, "failure")
    second = _outcome(plan, 1, "success")
    for duplicate in [
        dict(first, status="success", evidence=digest(99)),
        dict(second, evidence=first["evidence"]),
    ]:
        with pytest.raises(ValueError, match="Duplicate"):
            analyze(plan, [first, duplicate], expected_digest=plan["digest"])
    with pytest.raises(ValueError, match="Unpinned"):
        analyze(plan, [], expected_digest=digest("other"))
    altered = deepcopy(plan)
    altered["slots"].pop()
    altered.pop("digest")
    altered["digest"] = digest(altered)
    with pytest.raises(ValueError, match="Changed"):
        analyze(altered, [], expected_digest=altered["digest"])


def test_protocol_fails_closed_and_copies_inputs():
    spec = _input()
    original = schedule(spec)
    spec["pins"].clear()
    assert original == schedule(_input())
    bad = _input()
    bad["resets"].popitem()
    bad_policy = _input()
    bad_policy["policies"]["tool"] = bad_policy["policies"]["native"]
    for invalid in [spec, bad, bad_policy, dict(_input(), seeds=[1] * 5), dict(_input(), tasks=[8])]:
        with pytest.raises(ValueError):
            schedule(invalid)


def test_study_rechecks_linkage_and_external_adjudications(tmp_path):
    import hashlib

    from alpha_gym.data_engine.datasets.bundle import bundle
    from alpha_gym.data_engine.evaluation.paired import score_study
    from alpha_gym.data_engine.util import encode

    from .test_data_engine_cohort import _protocol, _replays, _setup

    source, private = _setup(tmp_path)
    out = tmp_path / "linked"
    summary = bundle(source, out, private, expected_digest=private["digest"], replays=_replays(source))
    release = out / "learner"
    protocol = _protocol(private, summary)
    plan = schedule(protocol)
    outcomes = tmp_path / "outcomes.jsonl"
    first, second = _outcome(plan, 0, "failure"), _outcome(plan, 1, "success")

    def save(*records):
        outcomes.write_text("".join(encode(r) + "\n" for r in records))

    save(first, second)
    pin = hashlib.sha256(outcomes.read_bytes()).hexdigest()

    def score():
        return score_study(
            plan, private, release, outcomes, expected_digest=plan["digest"], adjudications_digest=pin
        )

    assert score()["adjudications_digest"] == pin
    for changed in [
        (dict(first, status="success"), second),
        (dict(first, evidence=second["evidence"]), dict(second, evidence=first["evidence"])),
        (second,),
    ]:
        save(*changed)
        with pytest.raises(ValueError, match="adjudications digest"):
            score()
    save(first, second)
    (release / "unexpected").touch()
    with pytest.raises(ValueError, match="Release digest"):
        score()
    private["tasks"] = [2]
    with pytest.raises(ValueError, match="Cohort digest"):
        score()
