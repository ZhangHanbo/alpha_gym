"""Preserve the exploratory denominator and prevent private observations reaching carry."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.evaluation import shift_dynamics as study
from alpha_gym.data_engine.util import read, rows


def test_fixed_shift_proposals_match_static_screen():
    assert [seed for _, seed, _ in study.SCHEDULE] == [20261224, 20261225, 20261226]
    for _, seed, expected in study.SCHEDULE:
        assert study.proposal(seed, shoulder_clearance=True).sha256 == expected


def test_cli_keeps_all_scheduled_pairs_on_refusal_and_error(tmp_path, monkeypatch):
    calls = []

    def fake(task, seed, expected, journal):
        calls.append((task, seed, expected))
        if len(calls) == 2:
            raise RuntimeError("stopped")
        return dict(completed=len(calls) == 1)

    monkeypatch.setattr(study, "_trial", fake)
    dest = tmp_path / "run"
    assert study.main([str(dest)]) == 1
    report = read(dest / "report.json")
    assert report["scheduled"] == 3 and report["completed"] == 1
    assert [r["status"] for r in report["trials"]] == ["completed", "error", "incomplete"]
    with pytest.raises(FileExistsError):
        study.main([str(dest)])
    assert calls == list(study.SCHEDULE)


@pytest.mark.parametrize(
    "safety,ordered,completed", [(False, True, True), (True, True, False), (False, False, False)]
)
def test_rgb_projection_and_native_adjudication(tmp_path, monkeypatch, safety, ordered, completed):
    class Controller:
        def __init__(self, ctx):
            self.ctx = ctx

        def execute(self, name):
            assert name == "carry"
            assert set(self.ctx.obs) == {"instruction", "proprioception", "cameras"}
            assert set(self.ctx.obs["cameras"]["base_0_rgb"]) == {"rgb"}
            self.ctx.step(np.zeros(18))
            pytest.fail("Issued a second step after termination")

    runtime = SimpleNamespace(
        reset=lambda: dict(policy=dict(language="move", proprio=np.zeros(16)), debug=object()),
        render=lambda _: SimpleNamespace(rgb=np.zeros((2, 2, 3)), depth=object()),
        step=lambda _: SimpleNamespace(
            terminated=True,
            truncated=False,
            info=dict(
                control_step=1,
                success=True,
                safety_violation=safety,
                program=dict(ordered_coverage_complete=ordered),
            ),
        ),
    )
    monkeypatch.setattr(study, "Franka", Controller)
    journal = tmp_path / "actions.jsonl"
    result = study._carry(runtime, journal)
    assert result["completed"] is completed
    assert len(list(rows(journal))) == result["steps"] == 1
