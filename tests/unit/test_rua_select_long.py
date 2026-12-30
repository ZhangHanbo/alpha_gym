"""Eligibility and accounting for a strict, replay-confirmed long-task corpus."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from tools.rua.select_long import _decide, _selected


def inputs():
    p, ref = "robot_rgbd", "robocasa365/CloseDrawer@restock"
    group = f"{p}/{ref}"
    trials = []
    proofs = []
    rows = []
    for slot in range(4):
        paired = slot != 1
        checks = {key: dict(tenfold=True) for key in ("median", "slowest", "same_slot", "lower_bound")}
        trials.append(dict(slot=f"{slot:09d}", paired=paired, reset=f"state-{slot}", checks=checks))
        if paired:
            entry = dict(goal_last_three=True, retained_last_three=True)
            proofs.append(dict(group=group, slot=slot, public=entry.copy(), expert=entry.copy()))
        item = dict(slot=slot, reset=f"state-{slot}", accepted=paired, teacher_success=True)
        rows.append((SimpleNamespace(), item, ref, None))
    info = dict(profile=p, task=ref, extended=dict(trials=trials))
    return (
        dict(count=4, first_slot=0, groups={group: info}),
        dict(records=proofs),
        {"robot_rgbd/robocasa365": rows},
    )


def test_strict_selection_preserves_denominators_and_rejects_either_track():
    doc, replay, rows = inputs()
    originals = deepcopy(doc)
    replay["records"][1]["expert"]["retained_last_three"] = False
    replay["records"][2]["public"]["goal_last_three"] = False
    choices = _decide(doc, replay)
    assert doc == originals
    assert [d["excluded_by"] for d in choices.values()] == [
        [],
        ["unpaired"],
        ["expert_unstable"],
        ["public_lost_goal"],
    ]
    [(count, kept)] = _selected(rows, choices).values()
    assert count == 4 and len(kept) == 1 and kept[0][1]["slot"] == 0


@pytest.mark.parametrize("metric", ["median", "slowest", "same_slot", "lower_bound"])
def test_confirmed_pair_must_still_reach_multipliers(metric):
    doc, replay, _ = inputs()
    group = next(iter(doc["groups"].values()))
    group["extended"]["trials"][0]["checks"][metric]["tenfold"] = False
    assert not next(iter(_decide(doc, replay).values()))["admitted"]


@pytest.mark.parametrize("reason", ["duplicate", "unpaired", "missing", "wrong_group", "slot"])
def test_incomplete_or_mismatched_replay_cannot_reach_export(reason):
    doc, replay, _ = inputs()
    entries = replay["records"]
    if reason == "duplicate":
        entries.append(entries[0])
    elif reason == "missing":
        entries.pop()
    elif reason == "wrong_group":
        entries[0]["group"] = "unrelated"
    elif reason == "slot":
        next(iter(doc["groups"].values()))["extended"]["trials"].reverse()
    else:
        entries.append(dict(entries[0], slot=1))
    with pytest.raises(ValueError):
        _decide(doc, replay)


@pytest.mark.parametrize("reason", ["reset", "missing", "duplicate", "unpaired"])
def test_source_pair_changed_since_selection_is_rejected(reason):
    doc, replay, groups = inputs()
    rows = next(iter(groups.values()))
    if reason == "reset":
        rows[0][1]["reset"] = "replaced"
    elif reason == "missing":
        rows.pop()
    elif reason == "duplicate":
        rows.append(rows[0])
    else:
        rows[0][1]["teacher_success"] = False
    with pytest.raises(ValueError):
        _selected(groups, _decide(doc, replay))
