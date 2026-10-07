"""EvalResult dataclass + JSON report aggregation semantics."""

from alpha_gym.benchmarks.evaluation.runner import EvalResult, _build_report


def _ok_row(task_id="object_centric.causal_dual_franka_v1", sr=1.0, label="nominal", **kw) -> EvalResult:
    return EvalResult(
        task_id=task_id,
        sim="pybullet",
        robot="franka",
        episodes=5,
        success_rate=sr,
        wall_clock_s=1.0,
        mean_episode_steps=20.0,
        perturb_label=label,
        **kw,
    )


def test_eval_result_default_fields():
    r = _ok_row()
    assert r.split == "train"
    assert r.perturb_label == "nominal"
    assert r.subtask_completion_rates is None
    assert r.status == "ok"
    assert r.dr_axes_applied is None
    # The never-populated paraphrase metric was removed from the schema.
    assert not hasattr(r, "instruction_paraphrase_sr")


def test_per_task_and_headline_are_nominal_only():
    rows = [
        _ok_row(sr=1.0, label="nominal"),
        _ok_row(sr=0.6, label="single:lighting_intensity:level1"),
        _ok_row(sr=0.2, label="single:lighting_intensity:level2"),
    ]
    rep = _build_report(rows, policy_label="zero", split="train", perturb_mode="single")
    # Mixing nominal with perturbed cells described neither — per_task and
    # headline must use nominal rows only.
    assert rep["per_task"]["object_centric.causal_dual_franka_v1"]["mean_sr"] == 1.0
    assert rep["headline"]["mean_sr"] == 1.0
    assert abs(rep["perturbed_headline"]["mean_sr"] - 0.4) < 1e-9
    assert "lighting_intensity" in rep["per_axis"]


def test_report_carries_provenance_and_cell_seeds():
    rows = [_ok_row(seed_lo=100, seed_hi=105, horizon=120)]
    rep = _build_report(
        rows, policy_label="zero", split="train", perturb_mode="none", argv=["runner", "--tasks", "x"]
    )
    prov = rep["provenance"]
    for key in ("git_sha", "alpha_gym_version", "pybullet_version", "python", "argv", "timestamp_utc"):
        assert key in prov, key
    cell = next(iter(rep["cells"].values()))
    assert cell["seed_lo"] == 100 and cell["seed_hi"] == 105
    assert cell["horizon"] == 120


def test_skipped_rows_counted():
    rows = [
        _ok_row(sr=1.0),
        _ok_row(sr=0.0, status="skipped", reason="no DR support"),
    ]
    rep = _build_report(rows, policy_label="zero", split="train", perturb_mode="none")
    assert rep["headline"]["n_skipped"] == 1
