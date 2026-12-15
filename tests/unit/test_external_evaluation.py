"""Complete protocol cohorts and simulator-independent runner tests."""

from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym import Case, catalog
from alpha_gym.evaluation import external as scoring


@pytest.mark.parametrize(
    ("protocol", "selection", "tasks", "episodes"),
    [
        (scoring.CLASSIC, {}, 130, 6500),
        (scoring.PRO, {}, 160, 8000),
        (scoring.CASA, {"task_set": "target50", "split": "pretrain"}, 50, 2500),
        (scoring.CASA, {}, 317, 15850),
        (scoring.BEHAVIOR, {}, 100, 1000),
    ],
)
def test_native_populations(protocol, selection, tasks, episodes):
    header, cases = scoring._population(protocol, selection)
    assert (header["tasks"], len(cases)) == (tasks, episodes)
    assert {case.protocol_id for case in cases} == {protocol}
    assert all(case.manifest_sha256 == catalog.manifest_digest(case.env_id) for case in cases)
    assert header["cases"][0] == cases[0].record()
    if protocol == scoring.BEHAVIOR:
        assert {case.instance for case in cases} == set(range(10))
    if protocol == scoring.CASA:
        assert {case.split for case in cases} == {selection.get("split", "target")}
        assert cases[0].seed != cases[1].seed


@pytest.mark.parametrize(
    ("protocol", "filters"),
    [
        (scoring.CLASSIC, {"suite": "made_up"}),
        (scoring.PRO, {"limit": "1"}),
        (scoring.CASA, {"split": "demo"}),
        (scoring.BEHAVIOR, {"split": "train"}),
        (scoring.BEHAVIOR, {"task": "any"}),
        ("libero_classic", {}),
    ],
)
def test_invalid_population_filters(protocol, filters):
    with pytest.raises(ValueError):
        scoring._population(protocol, filters)


def test_rehashed_subset_rejected_before_launch(tmp_path):
    path = tmp_path / "cases.json"
    scoring.freeze(path, scoring.CLASSIC, suite="goal")
    with pytest.raises(FileExistsError):
        scoring.freeze(path, scoring.CLASSIC, suite="goal")
    manifest = json.loads(path.read_text())
    manifest["cases"].pop()
    manifest["episodes"] -= 1
    manifest.pop("population_sha256")
    manifest["population_sha256"] = scoring._digest(manifest)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="complete"):
        scoring._verify(path)
    with pytest.raises(SystemExit):
        scoring.main(["--manifest", str(path), "--max-steps", "2"])


class Simulator:
    action_spec = SimpleNamespace(contract="test")
    camera_names = ("lazy",)
    observation = {"cameras": {}, "instruction": "observe", "debug": True, "proprioception": np.ones(2)}

    def __init__(self, case):
        self.case = case
        self.steps = 0

    def reset(self):
        c = self.case
        info = {**c.record(), "control_step": 0, "secret": True}
        if c.protocol_id == scoring.BEHAVIOR:
            info.update(task=c.task_id, horizon=2, configured_timeout_steps=1)
            info.pop("seed")
        else:
            entry = catalog.task_entry(c.env_id, c.task_id)
            info.update(
                horizon=entry["horizon"],
                init_mode="saved",
                libero_revision=entry["revision"],
                identity={
                    "libero_pro": {"initial_state_index": c.instance, "bddl_sha256": entry["bddl_sha256"]}
                },
            )
        return self.observation, info

    def render(self, camera):
        assert camera == "lazy"
        return {"rgb": np.zeros((2, 2, 3)), "depth": np.ones((2, 2))}

    def step(self, action):
        self.steps += 1
        if self.case.protocol_id == scoring.BEHAVIOR:
            return (
                self.observation,
                1.0,
                False,
                self.steps == 2,
                {"success": False, "control_step": self.steps, "native_metrics": {"score": 0.25}},
            )
        if self.case.instance == 0:
            raise TimeoutError("unconfirmed")
        return self.observation, 0.0, True, False, {"success": True, "control_step": 1}


def policy(obs, info, spec):
    assert set(obs) == {"instruction", "proprioception", "cameras"}
    assert set(obs["cameras"]["lazy"]) == {"rgb"}
    assert not info and spec.contract == "test"
    return [0.0]


def test_complete_named_cohort_and_single_attempt_errors(monkeypatch, tmp_path):
    opened = []

    def launch(case):
        opened.append(case)
        return nullcontext(Simulator(case))

    monkeypatch.setattr(Case, "open", launch)
    path = tmp_path / "cases.json"
    out = tmp_path / "results.jsonl"
    header = scoring.freeze(path, scoring.PRO, suite="goal", perturbation="task")
    args = dict(policy=policy, policy_name="fixture", policy_version="v1", output=out)
    summary = scoring.evaluate(path, **args)
    assert len(opened) == 500 and header["episodes"] == 500
    assert summary["overall"]["errors"] == 10
    assert summary["overall"]["success_rate"] == 0.98
    assert summary["groups"]["suite_perturbation"]["goal/task"] == summary["overall"]
    assert len(summary["groups"]["task"]) == 10
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 1002 and rows[-1] == summary
    assert rows[0]["population_sha256"] == header["population_sha256"]
    assert rows[1]["type"] == "start" and rows[2]["type"] == "result"
    assert rows[2]["error_phase"] == "step" and rows[2]["control_steps"] == 0
    assert rows[4]["control_steps"] == 1 and rows[4]["horizon"] == 300
    with pytest.raises(FileExistsError):
        scoring.evaluate(path, **args)
    assert len(opened) == 500


def test_worker_provider_native_horizon_and_case_identity(monkeypatch, tmp_path):
    path = tmp_path / "behavior.json"
    scoring.freeze(path, scoring.BEHAVIOR)
    with pytest.raises(ValueError, match="endpoint provider"):
        scoring.evaluate(
            path, policy=policy, policy_name="fixture", policy_version="v1", output=tmp_path / "out"
        )
    _, cases = scoring._verify(path)
    selected = cases[0]

    def endpoint(case):
        assert case == selected
        return "worker:55000"

    def launch(case):
        assert case._runtime == {"endpoint": "worker:55000"}
        return nullcontext(Simulator(case))

    monkeypatch.setattr(Case, "open", launch)
    entry = catalog.task_entry(selected.env_id, selected.task_id)
    result = scoring._attempt(selected, entry, policy, endpoint)
    assert result["control_steps"] == 2 and result["truncated"] and not result["success"]
    assert result["native_metrics"]["score"] == 0.25
    assert "worker:55000" not in json.dumps(result)
    _, info = Simulator(selected).reset()
    with pytest.raises(ValueError, match="timeout"):
        scoring._reset_horizon(selected, entry, {**info, "horizon": 99})
    with pytest.raises(ValueError, match="disagrees"):
        scoring._reset_horizon(selected, entry, {**info, "instance": 2})


def test_keyboard_interrupt_leaves_attempt_record(monkeypatch, tmp_path):
    path = tmp_path / "manifest"
    out = tmp_path / "result"
    scoring.freeze(path, scoring.PRO, suite="10", perturbation="language")
    monkeypatch.setattr(Case, "open", lambda case: nullcontext(Simulator(case)))

    def abort(*args):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        scoring.evaluate(path, policy=abort, policy_name="fixture", policy_version="v1", output=out)
    assert [json.loads(line)["type"] for line in out.read_text().splitlines()] == ["run", "start"]


def test_cohort_projection_preserves_native_failures_and_refuses_reordered_ledger(monkeypatch, tmp_path):
    from alpha_gym.evaluation import cohorts

    monkeypatch.setattr(Case, "open", lambda case: nullcontext(Simulator(case)))
    filters = {"suite": "goal", "perturbation": "task"}
    args = dict(filters=filters, policy=policy, policy_name="fixture", policy_version="v1", output=tmp_path)
    projected = cohorts.evaluate(scoring.PRO, **args)
    ledger = tmp_path / "results.jsonl"
    lines = ledger.read_text().splitlines(keepends=True)
    assert projected["native_summary"] == json.loads(lines[-1])
    assert projected["native_summary"]["overall"]["errors"] == 10
    assert "official_sr" not in projected
    plan = cohorts.plan(scoring.PRO, **filters)
    assert [r["case_id"] for r in projected["trials"]] == [c["case_id"] for c in plan["cases"]]
    assert sum(r["completed"] for r in projected["trials"]) == 490
    assert projected["trials"][0]["error_phase"] == "step"
    with pytest.raises(FileExistsError):
        cohorts.evaluate(scoring.PRO, **args)
    lines[1], lines[3] = lines[3], lines[1]
    ledger.write_text("".join(lines))
    with pytest.raises(ValueError, match="receipt"):
        cohorts._project(ledger, plan, projected["native_summary"])


def test_cohort_interruption_keeps_unpaired_start_without_retries(monkeypatch, tmp_path):
    from alpha_gym.evaluation import cohorts

    def abort(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(Case, "open", lambda case: nullcontext(Simulator(case)))
    with pytest.raises(KeyboardInterrupt):
        cohorts.evaluate(
            scoring.PRO,
            filters={"suite": "10", "perturbation": "language"},
            policy=abort,
            policy_name="fixture",
            policy_version="v1",
            output=tmp_path,
        )
    records = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert [r["type"] for r in records] == ["run", "start"]
    assert (tmp_path / "manifest.json").is_file()


def test_verify_reconstructs_external_groups_and_rejects_short_or_forged_runs(monkeypatch, tmp_path):
    from alpha_gym.evaluation import cohorts

    monkeypatch.setattr(Case, "open", lambda case: nullcontext(Simulator(case)))
    args = dict(filters={"suite": "goal", "perturbation": "task"}, output=tmp_path)
    report = cohorts.evaluate(scoring.PRO, policy=policy, policy_name="fixture", policy_version="v1", **args)
    assert cohorts.verify(scoring.PRO, **args) == report
    assert "official_sr" not in report
    path = tmp_path / "results.jsonl"
    original = path.read_text().splitlines(keepends=True)
    for altered in (original[:-1], original + [original[-1]], original[:2] + original[4:]):
        path.write_text("".join(altered))
        with pytest.raises(ValueError):
            cohorts.verify(scoring.PRO, **args)
    for field in ("overall", "groups"):
        forged = json.loads(original[-1])
        scores = forged[field] if field == "overall" else forged[field]["suite"]["goal"]
        scores.update(success_rate=1.0, errors=0)
        path.write_text("".join(original[:-1]) + json.dumps(forged) + "\n")
        with pytest.raises(ValueError, match="summary"):
            cohorts.verify(scoring.PRO, **args)
    path.write_text("".join(original))
    with pytest.raises(ValueError, match="manifest"):
        cohorts.verify(scoring.PRO, filters={"suite": "spatial", "perturbation": "task"}, output=tmp_path)
    manifest = tmp_path / "manifest.json"
    frozen = json.loads(manifest.read_text())
    frozen["cases"].pop()
    manifest.write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="Manifest"):
        cohorts.verify(scoring.PRO, **args)
