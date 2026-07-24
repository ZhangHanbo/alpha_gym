"""Eval runner CLI smoke — exercises argument parsing + report aggregation.

Uses the zero policy + the existing `object_centric.franka_tabletop` task
spec. Skipped if mani_skill isn't installed (the eval runner requires it
for `make_backend`).
"""

import csv
import json
from pathlib import Path

import pytest

from alpha_gym.benchmarks.evaluation.runner import EvalResult, _build_report


def test_report_aggregation_only():
    """Schema-level test that doesn't spawn a sim."""
    rows = [
        EvalResult(task_id="t1", sim="maniskill", robot="franka",
                   episodes=5, success_rate=1.0, wall_clock_s=0.5,
                   perturb_label="nominal"),
        EvalResult(task_id="t1", sim="maniskill", robot="franka",
                   episodes=5, success_rate=0.6, wall_clock_s=0.5,
                   perturb_label="single:lighting_intensity:level1"),
        EvalResult(task_id="t2", sim="maniskill", robot="franka",
                   episodes=5, success_rate=0.0, wall_clock_s=0.5,
                   perturb_label="nominal", status="skipped",
                   reason="no DR support"),
    ]
    rep = _build_report(rows, policy_label="zero", split="train", perturb_mode="single")
    assert rep["headline"]["n_skipped"] == 1
    assert "t1" in rep["per_task"]
    # per_task is nominal-only (perturbed cells aggregate separately).
    assert rep["per_task"]["t1"]["mean_sr"] == pytest.approx(1.0)
    assert rep["perturbed_headline"]["mean_sr"] == pytest.approx(0.6)


@pytest.mark.requires_maniskill
@pytest.mark.slow
def test_runner_smoke(tmp_path, monkeypatch):
    """Full run with the zero policy on one task.

    The task spec's camera obs is overridden to "state": eval success now
    comes from projected info keys, and camera pipelines cannot run under
    the software-Vulkan fallback used on headless boxes.
    """
    pytest.importorskip("mani_skill")
    from alpha_gym.benchmarks import get
    from alpha_gym.benchmarks.evaluation import runner

    spec = get("object_centric.franka_tabletop")
    monkeypatch.setitem(spec.sim_kwargs, "obs_mode", "state")

    out_csv = tmp_path / "results.csv"
    out_json = tmp_path / "report.json"

    import sys
    argv_backup = sys.argv
    try:
        sys.argv = [
            "runner",
            "--tasks", "object_centric.franka_tabletop",
            "--episodes", "1",
            "--out", str(out_csv),
            "--out-report", str(out_json),
            "--policy", "zero",
            "--perturb", "none",
        ]
        runner.main()
    finally:
        sys.argv = argv_backup

    assert out_csv.exists()
    rows = list(csv.DictReader(out_csv.open()))
    assert rows, "no rows in CSV"
    # The cell must have RUN (not been skipped) and honored the declared
    # horizon: PickCube's registered TimeLimit is 50, the spec says 120 —
    # with the zero policy (no success) the episode runs the full horizon.
    assert rows[0]["status"] == "ok", rows[0]["reason"]
    assert float(rows[0]["mean_episode_steps"]) == 120.0
    assert rows[0]["policy"] == "zero"
    rep = json.loads(out_json.read_text())
    assert "headline" in rep
    assert "provenance" in rep


@pytest.mark.requires_maniskill
@pytest.mark.slow
def test_runner_rejects_unimplemented_split(tmp_path):
    pytest.importorskip("mani_skill")
    from alpha_gym.benchmarks.evaluation import runner

    import sys
    argv_backup = sys.argv
    try:
        sys.argv = [
            "runner", "--tasks", "object_centric.franka_tabletop",
            "--episodes", "1", "--split", "novel_object",
            "--out-dir", str(tmp_path),
        ]
        with pytest.raises(SystemExit) as exc_info:
            runner.main()
        assert "novel_object" in str(exc_info.value)
    finally:
        sys.argv = argv_backup
