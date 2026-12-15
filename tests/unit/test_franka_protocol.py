"""Frozen population, scoring boundaries and append-only evidence for ordered composition."""

from __future__ import annotations

import json
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.benchmarks.franka_dual_pnp_compose import protocol
from alpha_gym.benchmarks.franka_dual_pnp_compose.format import canonical_json_sha256
from alpha_gym.benchmarks.reproducibility import file_sha256
from alpha_gym.evaluation import franka, qualification


def test_population_and_physical_qualification():
    # v1 is immutable. Publish intentional population or scoring changes under a new protocol ID.
    assert (
        file_sha256(qualification.REFERENCE)
        == "e29e481d2d697e868e081905e94cb26dc05e4e2bb354ee6964bd0309548d6132"
    )
    plans = protocol.population()
    assert Counter((p.split, p.program.family) for p in plans) == {
        ("dev", "source"): 60,
        ("dev", "color"): 60,
        ("eval", "source"): 600,
        ("eval", "color"): 600,
    }
    assert len({p.scene_seed for p in plans}) == 1320
    assert plans[0].scene_seed == 663852184
    assert len({p.task_id for p in plans}) == 48
    ref = qualification.verify()
    assert ref["leakage_checks"] == qualification.leakage_checks()
    assert ref["leakage_checks"]["historical_order_overlap"] == {"dev": 24, "eval": 0}
    assert ref["leakage_checks"]["historical_episodes"] == 12900
    assert {p.episode_id for p in plans} == set(ref["qualification"]["reset_sha256"])
    assert ref["qualification"]["policy_steps"] == 0
    assert ref["qualification"]["rgb_frames"] == 3960
    assert all(not Path(k).is_absolute() for k in ref["specification"]["files_sha256"])


@pytest.mark.parametrize("split,index", [("dev", 5), ("eval", 50), ("dev", -1), ("dev", True), ("eval", 0.5)])
def test_rejects_replica_outside_the_protocol(split, index):
    task = next(t for t in protocol.definitions() if t.split == split)
    with pytest.raises(ValueError, match="replica"):
        protocol.resolve(task.task_id, index)


def test_bad_scene_and_reset_fingerprints_are_rejected(monkeypatch):
    plans = list(protocol.population())
    plans[-1] = replace(plans[-1], scene_seed=plans[0].scene_seed)
    monkeypatch.setattr(protocol, "population", lambda: plans)
    with pytest.raises(ValueError, match="scene seed"):
        qualification.leakage_checks()
    with pytest.raises(ValueError, match="measured reset"):
        qualification.qualified_manifest(
            [{"episode_id": p.episode_id, "reset_sha256": "f" * 64} for p in plans]
        )
    with pytest.raises(ValueError, match="failed reset"):
        qualification.qualified_manifest([{"error": "failed"}] * 1320)


def test_manifest_integrity_and_recomputed_source_drift(tmp_path):
    path = tmp_path / "modified.json"
    report = qualification.verify()
    report["specification"]["attempts_per_case"] = 2
    path.write_text(json.dumps({**report, "content_sha256": "invalid"}))
    with pytest.raises(ValueError, match="Damaged"):
        qualification.verify(path)
    path.write_text(json.dumps({**report, "content_sha256": canonical_json_sha256(report)}))
    with pytest.raises(ValueError, match="differ"):
        qualification.verify(path)


class FakeEnvironment:
    action_spec = SimpleNamespace(contract=franka.JOINT_POSITION, shape=(18,), frame="joint")

    def __init__(self, plan, ref):
        self.plan = plan
        self.ref = ref
        self.steps = 0

    def reset(self):
        plan = self.plan
        self.observation = {
            "instruction": plan.task_name_en,
            "proprioception": np.zeros(16),
            "cameras": {name: {"rgb": np.zeros((2, 2, 3)), "depth": object()} for name in protocol.CAMERAS},
            "debug": {"secret": True},
        }
        return self.observation, {
            "horizon": protocol.HORIZON,
            "control_step": 0,
            "manifest_sha256": file_sha256(qualification.REFERENCE),
            "env_id": "dual_franka",
            "program_id": plan.task_id,
            "protocol_id": protocol.PROTOCOL_ID,
            "task_id": "composition/" + plan.task_id,
            "replica_index": plan.replica_index,
            "split": plan.split,
            "seed": plan.scene_seed,
            "secret": True,
            "reset_sha256": self.ref["qualification"]["reset_sha256"][plan.episode_id],
        }

    def step(self, action):
        self.steps += 1
        assert np.asarray(action).shape == (18,)
        success = self.plan.program.family == "color"
        safety = not success and self.steps == 2
        program = {
            "success": success,
            "failure_code": "SAFETY_VIOLATION" if safety else None,
            "ordered_coverage_complete": success,
            "final_released_stable": success,
            "covered_objects": [[0, 1, 2], [3, 4, 5], [6, 7, 8] if success else []],
            "required_counts": [3] * 3,
        }
        return (
            self.observation,
            0.0,
            success or safety,
            False,
            {"program": program, "control_step": self.steps, "success": success, "safety_violation": safety},
        )


@pytest.fixture
def simulated_dev(monkeypatch):
    ref = qualification.verify()
    opened = []

    def factory(plan):
        assert plan.split == "dev"
        env = FakeEnvironment(plan, ref)
        opened.append(env)
        return nullcontext(env)

    monkeypatch.setattr(franka, "_open", factory)
    monkeypatch.setattr(qualification, "engine_identity", lambda: ref["engine"])
    return opened


def test_full_dev_attempts_and_observation_boundary(simulated_dev, tmp_path):
    output = tmp_path / "dev.jsonl"

    def policy(obs, info, spec):
        assert not info and set(obs) == {"instruction", "proprioception", "cameras"}
        assert all(set(f) == {"rgb"} for f in obs["cameras"].values())
        assert spec.contract == franka.JOINT_POSITION
        return np.zeros(18)

    args = dict(split="dev", output=output, policy=policy, policy_name="fixture", policy_version="v1")
    summary = franka.evaluate(**args)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(simulated_dev) == 120 and len(rows) == 242
    assert rows[0]["cases"] == 120 and rows[-1] == summary and summary["comparable"]
    starts = rows[1:-1:2]
    results = rows[2:-1:2]
    assert all(
        s["type"] == "start" and r["type"] == "result" and s["episode_id"] == r["episode_id"]
        for s, r in zip(starts, results, strict=True)
    )
    assert len({s["episode_id"] for s in starts}) == 120
    metrics = summary["overall"]
    assert metrics["success_rate"] == 0.5 and metrics["success_rate_ci95"] == [0.5, 0.5]
    assert metrics["stage_completion_rates"] == [1.0, 1.0, 0.5]
    assert metrics["safety_violation_rate"] == 0.5 and metrics["mean_control_steps"] == 1.5
    assert summary["families"]["color"]["success_rate"] == 1.0
    assert summary["families"]["source"]["success_rate"] == 0.0
    with pytest.raises(FileExistsError):
        franka.evaluate(**args)
    assert len(simulated_dev) == 120


def test_errors_count_as_one_failure_and_are_never_retried(simulated_dev, tmp_path):
    output = tmp_path / "errors.jsonl"

    def policy(*args):
        raise TimeoutError("policy unavailable")

    summary = franka.evaluate(
        split="dev", policy=policy, policy_name="fixture", policy_version="v1", output=output
    )
    assert len(simulated_dev) == 120
    assert summary["overall"]["success_rate"] == 0.0
    assert summary["overall"]["errors"] == 120 and not summary["comparable"]
    assert summary["overall"]["safety_unknown"] == 120
    assert all(env.steps == 0 for env in simulated_dev)
    result = json.loads(output.read_text().splitlines()[2])
    assert result["error_phase"] == "policy" and "TimeoutError" in result["error"]


def test_interruption_preserves_unfinished_attempt(simulated_dev, tmp_path):
    output = tmp_path / "interrupted.jsonl"

    def interrupted(*args):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        franka.evaluate(
            split="dev", policy=interrupted, policy_name="fixture", policy_version="v1", output=output
        )
    assert [json.loads(line)["type"] for line in output.read_text().splitlines()] == ["run", "start"]


def test_reset_identity_is_checked_before_policy(simulated_dev):
    result = franka._attempt(
        protocol.population()[0], lambda *_: np.zeros(18), manifest="outdated", reset_sha256=""
    )
    assert result["error_phase"] == "reset" and not result["success"] and simulated_dev[0].steps == 0


@pytest.mark.parametrize(
    "options",
    [
        {"control_mode": "velocity"},
        {"max_episode_steps": 19_999},
        {"cameras": ["base_0_rgb"]},
        {"seed": 42},
        {"replica_index": 5},
    ],
)
def test_runtime_rejects_protocol_overrides(options):
    from alpha_gym.playground.presets import _composition

    with pytest.raises(ValueError):
        _composition(task_id=protocol.definitions()[0].task_id, **options)


def test_engine_and_measured_reset_discrepancies_are_not_comparable(simulated_dev, tmp_path, monkeypatch):
    monkeypatch.setattr(qualification, "engine_identity", lambda: {"python": "alternate"})
    summary = franka.evaluate(
        split="dev",
        policy=lambda *_: np.zeros(18),
        policy_name="f",
        policy_version="v",
        output=tmp_path / "build.jsonl",
    )
    assert not summary["comparable"] and not summary["overall"]["errors"]
    row = franka._attempt(
        protocol.population()[0],
        lambda *_: np.zeros(18),
        manifest=file_sha256(qualification.REFERENCE),
        reset_sha256="different",
    )
    assert row["success"] and not row["reference_reset_match"]


def test_previous_adapter_imports_alias_the_playground():
    from alpha_gym.envs import _playground
    from alpha_gym.playground import presets

    assert _playground.presets is presets.presets
    assert _playground._composition is presets._composition
    assert _playground._AutolifePlayground is presets._AutolifePlayground


def test_intervals_resample_programs_as_clusters(simulated_dev, tmp_path):
    output = tmp_path / "clusters.jsonl"
    franka.evaluate(
        split="dev", policy=lambda *_: np.zeros(18), policy_name="fixture", policy_version="v1", output=output
    )
    rows = [
        record for line in output.read_text().splitlines() if (record := json.loads(line))["type"] == "result"
    ]
    for row in rows:
        row["success"] = row["task_id"].endswith("o1")
    summary = franka._summary(rows, True)
    # Every replica of a program has identical outcomes. Duplicating replicas
    # cannot narrow a correctly clustered interval.
    interval = summary["overall"]["success_rate_ci95"]
    assert interval[0] < 0.4 and interval[1] > 0.6
    assert franka._summary(rows * 2, True)["overall"]["success_rate_ci95"] == interval


@pytest.mark.parametrize("matched", [True, False])
def test_cohort_projection_requires_engine_comparability(simulated_dev, monkeypatch, tmp_path, matched):
    from alpha_gym.evaluation import cohorts

    if not matched:
        monkeypatch.setattr(qualification, "engine_identity", lambda: {"engine": "different"})
    result = cohorts.evaluate(
        protocol.PROTOCOL_ID,
        filters={"split": "dev"},
        policy=lambda *args: np.zeros(18),
        policy_name="fixture",
        policy_version="test",
        output=tmp_path,
    )
    assert (tmp_path / "manifest.json").read_bytes() == qualification.REFERENCE.read_bytes()
    summary = json.loads((tmp_path / "results.jsonl").read_text().splitlines()[-1])
    assert result["native_summary"] == summary
    assert len(simulated_dev) == len(result["trials"]) == 120
    assert all(row["completed"] for row in result["trials"])
    assert ("official_sr" in result) is matched
    if matched:
        assert result["official_sr"] == summary["overall"]["success_rate"] == 0.5


def test_offline_verify_checks_franka_engine_reset_manifest_and_summary(simulated_dev, tmp_path):
    from alpha_gym.evaluation import cohorts

    args = dict(filters={"split": "dev"}, output=tmp_path)
    report = cohorts.evaluate(
        protocol.PROTOCOL_ID,
        policy=lambda *args: np.zeros(18),
        policy_name="fixture",
        policy_version="test",
        **args,
    )
    assert cohorts.verify(protocol.PROTOCOL_ID, **args) == report
    path = tmp_path / "results.jsonl"
    original = path.read_text().splitlines(keepends=True)
    for index, changes, message in (
        (0, {"engine": {}}, "run identity"),
        (2, {"reset_sha256": "0" * 64}, "reset receipt"),
        (-1, {"comparable": False}, "summary"),
    ):
        modified = original.copy()
        modified[index] = json.dumps({**json.loads(modified[index]), **changes}) + "\n"
        path.write_text("".join(modified))
        with pytest.raises(ValueError, match=message):
            cohorts.verify(protocol.PROTOCOL_ID, **args)
    path.write_text("".join(original))
    with (tmp_path / "manifest.json").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="manifest"):
        cohorts.verify(protocol.PROTOCOL_ID, **args)
    assert len(simulated_dev) == 120  # Verification never opens another case.
