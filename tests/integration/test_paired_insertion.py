"""Run in Classic with ALPHA_GYM_TEST_LIBERO_CLASSIC=1 and both pinned archives."""

import os

import pytest

from alpha_gym.data_engine.cases import validate
from alpha_gym.data_engine.privileged.evaluate import evaluate_teacher
from alpha_gym.data_engine.tasks import generate_pairs
from alpha_gym.data_engine.tasks.pairs import check_pairs
from alpha_gym.data_engine.tasks.qualification import _probe_record
from alpha_gym.data_engine.util import read
from alpha_gym.data_engine.verification.teacher import replay_teacher


@pytest.mark.skipif(
    os.getenv("ALPHA_GYM_TEST_LIBERO_CLASSIC") != "1" or not os.getenv("ALPHA_GYM_LIBERO_PRO_ROOT"),
    reason="Requires the paired LIBERO runtimes",
)
def test_drawer_initial_state_controls_teacher_plan(tmp_path):
    pair = generate_pairs()["records"][104:106]
    probes = list(map(_probe_record, pair))
    assert not check_pairs(probes), probes
    for row, probe in zip(pair, probes, strict=True):
        path = tmp_path / row["id"]
        result = evaluate_teacher(validate(row), row=row, directory=path)
        assert result["success"], result
        assert replay_teacher(row, probe["physical_digest"], path)
        plan = read(path / "private/teacher/plan.json")
        expected = ["open", "carry"] if row["member"] == "A" else ["carry"]
        assert plan["refinement"][0]["operators"] == expected
        assert plan["alternatives"][0]["moves"][-1]["pitch_rad"] > 0
