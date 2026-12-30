"""No simulator or private API is needed for offline reporting."""

import pytest

from alpha_gym.data_engine.evaluation import metrics
from alpha_gym.data_engine.evaluation.report import discover
from alpha_gym.data_engine.util import append, read, write
from tests.unit.test_data_engine import _trace


def test_missing_unsealed_and_corrupted_runs_count_against_coverage(tmp_path):
    root = tmp_path / "runs"
    _trace(root / "ok")
    _trace(root / "broken")
    _trace(root / "partial", interrupted=True)
    (root / "broken/public/rgb-000001.npz").write_bytes(b"bad")
    for name in ("busy", "incomplete"):
        write(root / name / "metadata.json", read(root / "ok/metadata.json"))
    write(root / "busy/failure.json", {"reason": "Busy. Existing worker retained."})
    result = metrics.measure(discover([root]))
    total = result["overall"]
    assert total["cases"] == 1
    assert total["attempts"] == 5
    assert total["statuses"] == {"success": 1, "invalid": 1, "uncertain_step": 1, "busy": 1, "partial": 1}
    assert total["native_success"]["rate"] == 0.2
    assert total["native_success"]["ci95"][0] < 0.2 < total["native_success"]["ci95"][1]
    assert total["public_solve_at_1"]["rate"] is None
    assert total["data_yield"]["rate"] is None
    assert total["per_worker_hour"] is None
    assert total["decisions"] is None  # no inferred turns for old traces
    assert total["bytes"] == sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    assert len(result["groups"]) == 1


def test_only_first_frozen_attempt_counts_and_test_never_yields(tmp_path, monkeypatch):
    def result(path):
        ok = path.name != "first"
        return dict(
            status="episode_boundary",
            steps=2,
            calls=5,
            decisions=1,
            elapsed_s=6,
            qualified=True,
            success=ok,
            reset="pilot" if path.name in {"first", "retry"} else path.name,
            public_only=True,
            freeze_digest="proof",
            program="abc",
        )

    monkeypatch.setattr(metrics, "verify", result)
    monkeypatch.setattr(metrics, "quality", lambda _: True)
    for n, name in enumerate(("first", "retry", "test", "diagnostic", "unseen")):
        root = tmp_path / name
        row = dict(
            case=dict(env_id="dual_franka", task_id="t"),
            id="pilot" if n < 2 else name,
            parent_task="parent",
            scene_template="task",
            role="pilot" if n < 2 else name,
        )
        phase = "collection"
        if name == "test":
            phase = "test"
        if name == "diagnostic":
            phase = "diagnostic"
        if name == "unseen":
            row.update(role="production")
        write(
            root / "metadata.json",
            dict(
                schema="alpha_gym.trace/v2", row=row, phase=phase, profile="benchmark_rgb", started_ns=n + 1
            ),
        )
        write(root / "audit.json", dict(fingerprint=row["id"], safe=True))
        write(root / "private/frozen.json", {})
        write(root / "result.json", {})
        write(
            root / "private/timings.json", dict(reset=[1], storage=[0.1, 0.3], step=[1, 2], inference=[0.15])
        )
    result = metrics.measure(reversed(discover([tmp_path])))
    total = result["overall"]
    assert total["public_solve_at_1"]["rate"] == 2 / 3
    assert total["data_yield"]["rate"] == 1 / 3
    assert total["seconds"] == 30
    assert total["per_worker_hour"]["attempts"] == 600
    assert total["per_worker_hour"]["releasable_decisions"] == 120
    assert total["latency_s"]["inference"]["p95"] == 0.15
    assert total["latency_s"]["storage"]["p50"] == 0.2
    assert total["decisions"] == 5 and total["calls"] == 25
    assert total["distinct_layouts"] == 4
    assert all(g["releasable"] == 0 for g in result["groups"] if g["phase"] != "collection")


@pytest.mark.requires_pyarrow
def test_index_is_private_queryable_and_cannot_modify_source(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    source = tmp_path / "source"
    _trace(source)
    index = tmp_path / "index.parquet"
    report = metrics.measure([source, source], index)
    assert report["index"] == str(index)
    rows = pq.read_table(index).to_pylist()
    assert len(rows) == 1 and rows[0]["verified"] and rows[0]["status"] == "success"
    with pytest.raises(ValueError, match="outside"):
        metrics.measure([source], source / "raw.parquet")
    assert not (source / "raw.parquet").exists()


def test_teacher_success_requires_native_evidence_with_k_bound(tmp_path):
    for name in ("observed", "claimed"):
        root = tmp_path / name / "private" / "teacher"
        write(
            root / "evaluation.json",
            dict(
                success=True,
                status="solved",
                attempted=1,
                k=3,
                trials=[dict(reset="a", steps=1, success=True)],
            ),
        )
        write(root / "plan.json", dict(reset=dict(physical_digest="a", safe=True)))
        (root / "0").mkdir()
        append(root / "0/dispatch.jsonl", dict(step=0))
        if name == "observed":
            append(root / "0/confirmed.jsonl", dict(step=1, success=True, state_digest="state"))
    report = metrics.measure([], teacher_roots=(tmp_path,))
    (item,) = report["teacher"]
    assert item["k"] == 3 and item["solve_at_k"]["rate"] == 0.5
    assert item["statuses"] == {"invalid": 1, "solved": 1}
    assert report["overall"]["attempts"] == 0


@pytest.mark.parametrize(
    "mode", ["valid", "internal", "uncertain", "stationary", "unmet", "initial", "mistimed"]
)
def test_recovery_requires_independent_failure_then_measured_motion_then_native_goal(tmp_path, mode):
    from dataclasses import asdict

    import numpy as np

    from alpha_gym.core.contracts import ActionSpec
    from alpha_gym.data_engine.cases import example
    from alpha_gym.data_engine.datasets.verify import verify
    from alpha_gym.data_engine.failures import recoveries
    from alpha_gym.data_engine.harness.registry import registry, registry_id
    from alpha_gym.data_engine.privileged.state import sensors
    from alpha_gym.data_engine.recording.trace import SCHEMA, TraceRecorder
    from alpha_gym.data_engine.util import digest
    from tests.unit.test_data_engine import RGB, _inputs

    row = example(3, 0)
    write(
        tmp_path / "metadata.json",
        dict(schema=SCHEMA, row=row, profile=RGB, phase="diagnostic", producer="agent"),
    )
    write(tmp_path / "audit.json", dict(physical_digest="state", fingerprint="layout", safe=True))
    rec = TraceRecorder(tmp_path, RGB, ActionSpec("osc", (7,), "float64", "world"))
    tools = registry("libero_classic", RGB)
    program = dict(profile=RGB, registry_digest=registry_id(tools, {}))
    write(rec.public / "program.json", program)
    write(
        rec.public / "tools.json",
        dict(tools=[asdict(t) for t in tools.values()], providers={}, contract="osc"),
    )
    obs, cal = sensors(*_inputs(66), RGB)
    rec.observe(obs, cal, {}, dict(success=mode == "initial"))

    def begin(name, ref, parent=None):
        rec.begin(
            dict(
                tool=name,
                version="1.0",
                arguments={},
                start_step=rec.tick,
                observation_step=rec.tick,
                call_id=ref,
                parent_call_id=parent,
                caller="skill" if parent else "agent",
            )
        )

    def end(ref, status, steps=0):
        rec.end(
            dict(
                call_id=ref,
                steps_executed=steps,
                end_step=rec.tick,
                result=dict(status=status, reason="grasp_lost" if status == "failed" else ""),
            )
        )

    rec.start_decision([dict(tool="open", arguments={})])
    begin("open", "1")
    if mode == "internal":
        begin("locate", "inner", "1")
        end("inner", "failed")
    end("1", {"internal": "success", "uncertain": "uncertain"}.get(mode, "failed"))
    rec.end_decision()
    rec.start_decision([dict(tool="open", arguments={})])
    begin("open", "2")
    success = mode != "unmet"
    for j in range(2):
        rec.command("2", np.array([0.01, 0, 0, 0, 0, 0, -1]))
        observed = success and (mode == "mistimed" or j > 0)
        if j == 1 and mode != "stationary":
            obs["proprioception"]["robot0_joint_pos"][0] = 0.1
        info = dict(success=observed)
        rec.observe(obs, cal, {}, info)
        rec.confirm(info, 0, False, False)
    end("2", "success", steps=2)
    rec.end_decision()
    rec.seal(
        dict(
            case=row["id"],
            profile=RGB,
            phase="diagnostic",
            success=success,
            program=digest(program),
            reset="state",
            qualified=True,
            status="finished",
        )
    )
    result = verify(tmp_path)
    assert recoveries(tmp_path, result) == ({1} if mode == "valid" else set())
    score = metrics.measure([tmp_path])["overall"]["recovery"]
    assert score["wins"] == (mode == "valid")
    assert score["total"] == (mode not in ("internal", "uncertain", "initial"))
