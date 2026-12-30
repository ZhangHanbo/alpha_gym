"""A verified native replay must agree with the recorded operation journal."""

from __future__ import annotations

from copy import deepcopy

import pytest

from alpha_gym.data_engine.util import digest, file_hash, write
from tools.rua.check_replay import RESTOCK, WORKER, _check_result, _validate_probe


def _example():
    case = dict(task="libero_classic/libero_goal/8@service", profile="robot_rgbd")
    event = dict(stage=1, step=4, effect="on(first,green)", following_steps=2, supported_steps=1)
    metric = dict(steps=6, seconds=0.3, events=[event])
    trial = dict(reset="reset_1", slot="000000001", measurement=dict(public=metric, expert=metric))
    point = dict(placed=True, drift_m=0.003)
    tick = dict(
        items={name: point for name in ("first", "second", "third")},
        retained=True,
        drawer_delta_m=None,
        opening_m=None,
    )
    observed = dict(
        step=4,
        effect="on(first,green)",
        onset=point,
        follow_up=[dict(point, placed=False), point],
    )
    probe = dict(
        kind="detached_fixed_surroundings",
        drawer=None,
        ticks=3,
        seconds=0.15,
        retained_ticks=3,
        retained_last_three=True,
        checks=[dict(tick, tick=i) for i in range(1, 4)],
    )
    one = dict(steps=6, exact_states=7, probe=probe, events=[observed], teacher={})
    doc = dict(
        schema="alpha_gym.rua.horizon_replay/v2",
        **case,
        reset=trial["reset"],
        slot=1,
        report="source",
        checker=file_hash(WORKER),
        public=one,
        expert=deepcopy(one),
    )
    doc["expert"]["teacher"] = dict(
        search={}, matched_actions=6, phases=dict(carry_first_green=dict(start=0, first_difference=2))
    )
    return doc, case, trial


@pytest.mark.parametrize(
    ("opening", "closed", "stationary"),
    [
        (0.002, True, False),
        (0.014, False, True),
        (0.010, True, True),
        (0.024, False, False),
    ],
)
def test_independent_drawer_direction_and_displacement(opening, closed, stationary):
    doc, _, trial = _example()
    probe = doc["expert"]["probe"]
    probe["drawer"] = dict(span_m=0.2, terminal_fraction=0.05, terminal_opening_m=0.010)
    for tick in probe["checks"]:
        tick.update(drawer_delta_m=abs(opening - 0.010), opening_m=opening, retained=stationary)
    probe.update(retained_last_three=stationary, retained_ticks=3 * stationary)
    metric = trial["measurement"]["expert"]
    result = _validate_probe(probe, metric, RESTOCK, 3)
    assert result["goal_last_three"] is closed
    assert result["closing_travel_m"] == pytest.approx(0.01 - opening)
    probe["checks"][-1]["opening_m"] = 0.05
    with pytest.raises(ValueError, match="signed drawer"):
        _validate_probe(probe, metric, RESTOCK, 3)


def test_replay_reports_real_contact_gap(tmp_path):
    doc, case, trial = _example()
    path = tmp_path / "replay.json"
    write(path, dict(doc, sha256=digest(doc)))
    result = _check_result(path, case, trial, "source", 3)
    assert result["public"]["interruptions"][0]["loss_ticks"] == [1]
    assert result["expert"]["exact_states"] == 7


@pytest.mark.parametrize(
    "defect",
    [
        "wrong_support",
        "missing_item",
        "early_probe",
        "wrong_measurement",
        "changed_worker",
        "wrong_tick",
        "wrong_reset",
        "changed_action_count",
        "fake_success",
        "changed_origin",
        "bad_teacher_clock",
        "bad_teacher_phase",
        "bad_teacher_comparison",
        "teacher_in_public",
    ],
)
def test_replay_validates_more_than_the_file_digest(tmp_path, defect):
    doc, case, trial = _example()
    expert = doc["expert"]
    probe = expert["probe"]
    if defect == "wrong_support":
        expert["events"][0]["follow_up"][0]["placed"] = True
    elif defect == "missing_item":
        probe["checks"][-1]["items"].pop("third")
    elif defect == "early_probe":
        probe["seconds"] = 0.05
    elif defect == "wrong_measurement":
        expert["events"][0]["step"] += 1
    elif defect == "changed_worker":
        doc["checker"] = "different"
    elif defect == "wrong_tick":
        probe["checks"][1]["tick"] = 1
    elif defect == "wrong_reset":
        doc["reset"] = "reset_2"
    elif defect == "changed_action_count":
        expert["exact_states"] += 1
    elif defect == "fake_success":
        probe["checks"][-1]["items"]["third"] = dict(placed=False, drift_m=0.08)
    elif defect == "changed_origin":
        expert["events"][0]["onset"] = dict(placed=False)
    elif defect == "bad_teacher_clock":
        expert["teacher"]["matched_actions"] -= 1
    elif defect == "bad_teacher_phase":
        expert["teacher"]["phases"].clear()
    elif defect == "bad_teacher_comparison":
        expert["teacher"]["phases"]["carry_first_green"]["first_difference"] = 6
    elif defect == "teacher_in_public":
        doc["public"]["teacher"] = deepcopy(expert["teacher"])
    path = tmp_path / "replay.json"
    write(path, dict(doc, sha256=digest(doc)))
    with pytest.raises(ValueError):
        _check_result(path, case, trial, "source", 3)
