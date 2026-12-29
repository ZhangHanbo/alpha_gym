"""Regression checks for evidence completeness, retries and fixed-denominator horizon reviews."""

from __future__ import annotations

from copy import deepcopy

import pytest

from tools.rua.check_horizon import _cohort, _compare, _grips, _ratios, _support


def _sample(slot, time, *, operations=1, paired=True):
    entry = dict(
        slot=f"{slot:09d}",
        reset=str(slot),
        seed=slot,
        fingerprint=f"state_{slot}",
        paired=paired,
        first_success=paired,
        teacher_first_success=True,
        teacher_success=True,
        accepted=paired,
        first_pass=paired,
        infrastructure=False,
        teacher_status="solved",
        status="episode_boundary" if paired else "uncertain",
    )
    if paired:
        entry["measurement"] = dict(
            operations=operations,
            public=dict(active_s=time, support={"placements": operations}),
            expert=dict(active_s=time, conservative_s=time, support={"placements": operations}),
        )
    return entry


def test_fixed_range_includes_failures_and_reports_sensitivity():
    short = {i: _sample(i, v, paired=i != 2) for i, v in enumerate((1.0, 3.0, 100.0))}
    long = {i: _sample(i, 24.0, operations=15, paired=i != 2) for i in range(3)}
    long[1]["measurement"]["expert"]["conservative_s"] = 19.99
    summary = _compare(_cohort(short, range(3)), _cohort(long, range(3)))
    assert summary["qualified"]["total"] == 3
    assert summary["qualified"]["count"] == 1
    assert summary["observed_matches"] == dict(
        median=2, lower_bound=1, slowest=0, same_slot=1, same_slot_total=2
    )
    assert summary["support"]["expert"]["placements"] == 30
    assert _compare(dict(trials=[]), dict(trials=[]))["evaluable"] is False


def test_no_survivor_only_range_or_duplicate_physical_evidence():
    with pytest.raises(ValueError, match="range"):
        _cohort({0: _sample(0, 1)}, range(2))
    for field in ("reset", "fingerprint", "seed"):
        cohort = {i: _sample(i, 1) for i in range(2)}
        cohort[1][field] = cohort[0][field]
        with pytest.raises(ValueError, match="Repeated"):
            _cohort(cohort, range(2))


def test_all_three_ratios_must_pass_before_rounding():
    measured = _sample(1, 10.0, operations=10)["measurement"]
    baseline = dict(public=1.0, expert=1.0, operations=1)
    assert _ratios(measured, baseline)["tenfold"]
    for axis in baseline:
        changed = deepcopy(measured)
        if axis == "operations":
            changed[axis] = 9
        else:
            changed[axis]["active_s"] = 9.9999999
        assert not _ratios(changed, baseline)["tenfold"]


def test_no_follow_up_is_distinct_from_observed_loss_or_legacy_missing_support():
    events = [
        dict(effect="on(first,red)", following_steps=10, supported_steps=9),
        dict(effect="on(first,blue)", following_steps=10, supported_steps=10),
        dict(effect="on(third,plate)", following_steps=0, supported_steps=0),
        dict(effect="native", following_steps=None, supported_steps=None),
    ]
    counts = _support(events)
    assert counts["no_follow_up"] == counts["interrupted"] == counts["full_support"] == 1
    assert counts["supported_ticks"] == 19 and counts["measured_ticks"] == 20
    events[0]["supported_steps"] = None
    with pytest.raises(ValueError, match="Missing support"):
        _support(events)


def test_multiple_gripper_closures_are_not_distinct_operations():
    def journal(values):
        return [dict(phase="carry_first_red", action=[0.0] * 6 + [v]) for v in values]

    assert _grips(journal([-1, 1, 1, -1, 1, 1, -1])) == {"carry_first_red": dict(ticks=7, closes=2)}
    for sequence in ([-1, -1], [-1, 1, 1]):
        with pytest.raises(ValueError, match="grasp cycle"):
            _grips(journal(sequence))
