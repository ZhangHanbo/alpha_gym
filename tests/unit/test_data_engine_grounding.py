"""Diagnostics count the matched parent even when the controller abstains or fails."""

import numpy as np
import pytest

from tools.data_gen.audit_franka_grounding import CONDITIONS, SEEDS, assess, first_request, summarize


def test_matches_require_unique_pickup_and_right_arm():
    points = np.array([[-0.3, 0.2], [0.3, 0.2]])
    request = dict(status="requested", arm="left", xy=[-0.3, 0.2])
    assert assess(request, 0, "left", points)["hit"]
    assert not assess(request, 0, "right", points)["hit"]
    assert not assess(request, 1, "left", points)["hit"]
    assert assess(request, 0, "left", points[[0, 0]])["picked"] is None
    assert assess(dict(request, xy=[-0.311, 0.2]), 0, "left", points)["picked"] is None
    with pytest.raises(ValueError, match="Invalid"):
        assess(dict(request, xy=[np.nan, 0.0]), 0, "left", points)


def test_no_visible_scene_is_an_observed_miss():
    request = first_request(np.zeros((32, 32, 3), dtype=np.uint8))
    assert request == dict(status="no_request", reason="table_not_visible")
    result = assess(request, 0, "right", np.zeros((1, 2)))
    assert not result["arm_hit"] and not result["hit"] and result["picked"] is None


def test_matched_denominator_and_counterfactual_targets():
    rows = []
    for seed in SEEDS:
        for condition in CONDITIONS:
            target = int(condition == "swap")
            rows.append(
                dict(
                    seed=seed,
                    condition=condition,
                    status="observed",
                    arm=("left", "right")[target],
                    target=target,
                    picked=target,
                    hit=True,
                    arm_hit=True,
                )
            )
    rows[0].update(status="error", picked=None, hit=False, arm_hit=False)
    rows[4].update(request=dict(status="no_request"), picked=None, hit=False, arm_hit=False)
    assert summarize(rows) == dict(
        scheduled=48,
        errors=1,
        no_request=1,
        hits={"base": 15, "swap": 15, "sham": 16},
        paired_arm_hits=30,
        both_correct=14,
        all_correct=14,
        sham_stable=15,
    )
    with pytest.raises(ValueError, match="schedule"):
        summarize(rows[:-1])
    rows[1]["target"] = rows[0]["target"]
    with pytest.raises(ValueError, match="matched"):
        summarize(rows)
