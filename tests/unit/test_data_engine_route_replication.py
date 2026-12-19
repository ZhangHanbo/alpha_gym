"""Exercise the prospective raw/calibrated comparison without opening any native results."""

import numpy as np
import pytest

from alpha_gym.data_engine.cases.franka_replication import FAMILIES
from alpha_gym.data_engine.evaluation.route_replication import VIEWS, schedule
from alpha_gym.data_engine.evaluation.route_replication_report import summarize
from alpha_gym.data_engine.harness.adapters.franka_photometry import calibrate, correct


def test_pixel_calibration_exact_only_and_nonmutating():
    bright = [[200, 40, 20], [40, 200, 20], [20, 40, 200]]
    shade = [[180, 36, 18], [36, 180, 18], [18, 36, 180]]
    train = np.asarray([bright * 2 + shade], dtype=np.uint8)
    pairs = calibrate([train])
    frame = np.asarray([shade + [[179, 36, 18], [20, 20, 20]]], dtype=np.uint8)
    result = correct(frame, pairs)
    assert frame[0, :3].tolist() == shade
    assert result[0, :3].tolist() == bright
    assert np.array_equal(result[:, 3:], frame[:, 3:])
    assert np.array_equal(correct(result, pairs), result)
    with pytest.raises(ValueError, match="shaded"):
        calibrate([train[:, :3]])
    with pytest.raises(ValueError, match="uint8"):
        correct(frame.astype(float), pairs)


def test_replication_never_reuses_template_across_parents_and_tracks_missingness():
    records = schedule()
    assert len(records) == 48
    assert len({r["parent"] for r in records}) == 16
    trials = []
    for row in records:
        for arm in VIEWS:
            ok = arm == "calibrated" or row["route"] == "direct_left"
            score = dict(
                correct=ok,
                route_hit=ok,
                target_hit=ok,
                selected=row["target"] if ok else None,
                tool=row["route"],
            )
            trials.append(
                dict(key=row["key"], arm=arm, status="observed", success=ok, score=score, controller="miss")
            )
    before = summarize(records, trials)
    assert before["completion"] == dict(wins=24, losses=0, both=24, neither=0, unknown=0)
    assert before["views"]["raw"]["total"]["both_completed"] == 0
    assert all(before["views"]["calibrated"]["families"][f]["both"] == 8 for f in FAMILIES)
    trials[1] = dict(key=records[0]["key"], arm="calibrated", status="error")
    after = summarize(records, trials)
    assert after["decision"]["unknown"] == 1
    assert after["views"]["calibrated"]["total"]["both_completed"] == 15
    assert after["views"]["calibrated"]["total"]["n"] == 48
    with pytest.raises(ValueError, match="paired"):
        summarize(records, trials[:-1])
