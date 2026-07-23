"""EvalResult dataclass + JSON aggregation."""

from alpha_gym.benchmarks.evaluation.runner import EvalResult, _build_report


def _ok_row(task_id="object_centric.franka_tabletop", sr=1.0,
            label="nominal") -> EvalResult:
    return EvalResult(
        task_id=task_id, sim="maniskill", robot="franka",
        episodes=5, success_rate=sr, wall_clock_s=1.0,
        mean_episode_steps=20.0, perturb_label=label,
    )


def test_eval_result_default_fields():
    r = _ok_row()
    assert r.split == "train"
    assert r.perturb_label == "nominal"
    assert r.subtask_completion_rates is None
    assert r.status == "ok"


def test_build_report_aggregates():
    rows = [
        _ok_row(sr=1.0, label="nominal"),
        _ok_row(sr=0.8, label="single:lighting_intensity:level1"),
        _ok_row(sr=0.4, label="single:lighting_intensity:level2"),
    ]
    rep = _build_report(rows, policy_label="bc:test", split="train", perturb_mode="single")
    assert rep["headline"]["mean_sr"] > 0
    assert "object_centric.franka_tabletop" in rep["per_task"]
    assert "lighting_intensity" in rep["per_axis"]
