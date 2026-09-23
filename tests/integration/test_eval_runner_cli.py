"""Eval runner CLI smoke — exercises argument parsing + report aggregation.

Uses the zero policy + the existing `object_centric.causal_dual_franka_v1` task
spec. Skipped if mani_skill isn't installed (the eval runner requires it
for `make_backend`).
"""

import csv
import json

import pytest

from alpha_gym.benchmarks.evaluation.runner import EvalResult, _build_report


def test_report_aggregation_only():
    """Schema-level test that doesn't spawn a sim."""
    rows = [
        EvalResult(
            task_id="t1",
            sim="pybullet",
            robot="franka",
            episodes=5,
            success_rate=1.0,
            wall_clock_s=0.5,
            perturb_label="nominal",
        ),
        EvalResult(
            task_id="t1",
            sim="pybullet",
            robot="franka",
            episodes=5,
            success_rate=0.6,
            wall_clock_s=0.5,
            perturb_label="single:lighting_intensity:level1",
        ),
        EvalResult(
            task_id="t2",
            sim="pybullet",
            robot="franka",
            episodes=5,
            success_rate=0.0,
            wall_clock_s=0.5,
            perturb_label="nominal",
            status="skipped",
            reason="no DR support",
        ),
    ]
    rep = _build_report(rows, policy_label="zero", split="train", perturb_mode="single")
    assert rep["headline"]["n_skipped"] == 1
    assert "t1" in rep["per_task"]
    # per_task is nominal-only (perturbed cells aggregate separately).
    assert rep["per_task"]["t1"]["mean_sr"] == pytest.approx(1.0)
    assert rep["perturbed_headline"]["mean_sr"] == pytest.approx(0.6)


@pytest.mark.requires_pybullet
def test_runner_smoke(tmp_path, monkeypatch):
    import sys

    from alpha_gym import benchmarks
    from alpha_gym.benchmarks.evaluation import runner

    task = "object_centric.causal_dual_franka_v1"
    spec = benchmarks.get(task)
    spec.horizon = 3
    monkeypatch.setitem(benchmarks._REGISTRY, task, spec)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--tasks",
            task,
            "--episodes",
            "2",
            "--seeds",
            "2",
            "--split",
            "test",
            "--out-dir",
            str(tmp_path),
        ],
    )
    runner.main()
    with (tmp_path / "results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert all(r["status"] == "ok" for r in rows), rows
    assert [int(r["seed_lo"]) for r in rows] == [1000, 1002]
    assert all(float(r["mean_episode_steps"]) == 3.0 for r in rows)
    assert "pybullet_version" in json.loads((tmp_path / "report.json").read_text())["provenance"]


def test_runner_rejects_unimplemented_split(tmp_path, monkeypatch):
    import sys

    from alpha_gym.benchmarks.evaluation import runner

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--tasks",
            "object_centric.causal_dual_franka_v1",
            "--episodes",
            "1",
            "--split",
            "novel_object",
            "--out-dir",
            str(tmp_path),
        ],
    )
    with pytest.raises(SystemExit, match="novel_object"):
        runner.main()


def test_runner_prevents_seed_partition_overlap(tmp_path, monkeypatch):
    import sys

    from alpha_gym.benchmarks.evaluation import runner

    monkeypatch.setattr(
        sys,
        "argv",
        ["runner", "--tasks", "all", "--episodes", "501", "--seeds", "2", "--out-dir", str(tmp_path)],
    )
    with pytest.raises(SystemExit):
        runner.main()
    assert not (tmp_path / "results.csv").exists()
