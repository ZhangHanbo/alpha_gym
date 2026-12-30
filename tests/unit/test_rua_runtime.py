"""Interrupted acquisition, sealed retries and immutable registration."""

from __future__ import annotations

import sqlite3
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing

import pytest

from alpha_gym.data_engine.execution import host, isolation
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.rua import pipeline, slots
from alpha_gym.data_engine.rua.scaling import _confirmed_progress
from alpha_gym.data_engine.rua.setup import exclusive
from alpha_gym.data_engine.tasks import qualification
from alpha_gym.data_engine.util import digest, read, write


def test_retry_opening_is_registered_for_both_service_profiles():
    for profile in ("benchmark_rgb", "robot_rgbd"):
        tools = registry("libero_classic", profile, {})
        assert "rim_radius_m?:m" in tools["carry"].inputs
    assert "back_project" not in registry("libero_classic", "benchmark_rgb", {})


def test_shards_partition_nonzero_range_and_reject_empty():
    parts = [set(pipeline.selection(31, 17, f"{i}/5")) for i in range(5)]
    assert set.union(*parts) == set(range(31, 48))
    assert sum(map(len, parts)) == 17
    for shard in ("-1/2", "2/2", "3/5", "1", "1/0", "one/2"):
        with pytest.raises(ValueError):
            pipeline.selection(0, 3, shard)


def test_competing_owner_and_released_lease(tmp_path):
    path = tmp_path / ".lease"
    with exclusive(path), pytest.raises(OSError), exclusive(path):
        pytest.fail("second lease acquired")
    with exclusive(path):
        assert path.is_file()


@pytest.mark.parametrize("error", ["StepUncertainError", "ValueError"])
def test_reset_checkpoint_respects_attempts_and_rechecks_identity(tmp_path, monkeypatch, error):
    row = dict(id="scene", case=dict(env_id="robocasa365"), seed=4)
    results = iter([dict(status="error", error_type=error), dict(status="valid")])
    calls = []
    isolated = []

    def probe(received, *_):
        calls.append(received["seed"])
        return next(results)

    def isolate(fn, *args):
        isolated.append(True)
        return fn(*args)

    monkeypatch.setattr(qualification, "_probe_record", probe)
    monkeypatch.setattr(isolation, "isolated", isolate)
    retry = error == "StepUncertainError"
    for _ in range(2):
        result = qualification._checkpointed(row, None, None, tmp_path)
        assert result["status"] == ("valid" if retry else "error")
        result["status"] = "mutated"
    assert isolated == [True] * retry
    assert calls == [4] * (1 + retry)
    path = tmp_path / "scene.json"
    saved = read(path)
    assert len(saved["attempts"]) == len(calls)
    assert saved["attempts"][0]["error_type"] == error
    with pytest.raises(ValueError, match="cohort"):
        qualification._checkpointed(dict(row, seed=9), None, None, tmp_path)
    saved["attempts"][-1]["status"] = "forged"
    write(path, saved)
    with pytest.raises(ValueError, match="cohort"):
        qualification._checkpointed(row, None, None, tmp_path)


def test_reset_checkpoint_preserves_transient_history_and_replays_teacher(tmp_path, monkeypatch):
    row = dict(id="pilot", case=dict(env_id="libero_classic"))
    results = iter(
        [dict(error_type="TimeoutError")] * 3
        + [dict(status="valid", teacher_solved=value) for value in (True, False)]
    )
    monkeypatch.setattr(qualification, "_probe_record", lambda *_: next(results))
    evidence = {"pilot": {"teacher": "teacher.json"}}
    assert qualification._checkpointed(row, None, evidence, tmp_path)["error_type"] == "TimeoutError"
    for expected in (True, False):
        result = qualification._checkpointed(row, None, evidence, tmp_path)
        assert result["teacher_solved"] is expected
    assert len(read(tmp_path / "pilot.json")["attempts"]) == 5


def test_transaction_rolls_back_layout_or_reset_conflict(tmp_path):
    lock = tmp_path / "frozen.json"
    write(lock, dict(evidence=[dict(reset="reserved", layout="protected")]))
    run = dict(root=tmp_path, lock=lock)

    def item(i):
        return dict(
            accepted=True, slot=f"{i:09d}", reset=f"seed{i}", fingerprint=f"layout{i}", digest=f"seal{i}"
        )

    pipeline._reserve(run, [item(0)], "one")
    pipeline._reserve(run, [item(0)], "one")
    for bad in (
        dict(item(2), fingerprint="layout0"),
        dict(item(2), reset="seed0"),
        dict(item(2), fingerprint="protected"),
        dict(item(2), reset="reserved"),
        item(0),
    ):
        with pytest.raises(ValueError):
            pipeline._reserve(run, [item(1), bad], "two")
        with closing(sqlite3.connect(tmp_path / "index.sqlite")) as db:
            assert db.execute("SELECT slot FROM members").fetchall() == [("000000000",)]


def _trial(path):
    row = dict(id="sample", case=dict(env_id="libero_classic"))
    frozen = dict(calls=["open"])
    options = dict(
        profile="robot_rgbd",
        phase="validation",
        frozen=frozen,
        expected_reset="reset",
        models={"segment": dict(sha256="weights")},
    )
    result = dict(
        status="failed",
        public_only=True,
        reset="reset",
        phase=options["phase"],
        profile=options["profile"],
        program=digest(frozen),
    )
    write(path / "result.json", result)
    write(path / "metadata.json", dict(row=row, toolset="skills"))
    write(path / "public/tools.json", dict(providers=dict(segment="weights")))
    return row, options, result


def test_screen_reuses_policy_failure_only_with_original_contract(tmp_path, monkeypatch):
    from alpha_gym.data_engine.datasets import verify

    path = tmp_path / "episodes/sample/00"
    row, options, result = _trial(path)
    monkeypatch.setattr(verify, "verify", lambda p: read(p / "result.json"))
    monkeypatch.setattr(host, "attempt", lambda *a, **kw: pytest.fail("must not re-run"))
    assert isolation.screen(row, path, **options) == result
    for changed in (
        dict(frozen=dict(calls=["close"])),
        dict(toolset="minimal"),
        dict(phase="search"),
        dict(profile="benchmark_rgb"),
        dict(expected_reset="other"),
        dict(models={}),
        dict(models=dict(segment=dict(sha256="different"))),
    ):
        with pytest.raises(ValueError, match="evidence changed"):
            isolation.screen(row, path, **(options | changed))


def test_unsealed_acquisition_and_transient_trial_are_retained(tmp_path, monkeypatch):
    path = tmp_path / "episodes/sample/00"
    write(path / "partial", dict(marker=1))
    row = dict(id="x", case=dict(env_id="libero_classic"))
    attempts = []

    def attempt(_row, folder, **_):
        assert not folder.exists()
        attempts.append(_row)
        if len(attempts) == 1:
            record = dict(
                status="error", error_type="BrokenPipeError", case="x", phase="search", profile="robot_rgbd"
            )
            write(folder / "failure.json", record)
            return record
        return dict(status="uncertain", success=False)

    monkeypatch.setattr(host, "attempt", attempt)
    assert isolation.screen(row, path, phase="search", profile="robot_rgbd")["status"] == "uncertain"
    assert len(attempts) == 2
    assert len(list(tmp_path.glob("interruptions/sample/*/failure.json"))) == 1
    assert len(list(tmp_path.glob("interruptions/sample/*/partial"))) == 1


def test_retry_native_exit_exactly_once(monkeypatch):
    entries = []

    def isolated(fn, run, index, retries):
        entries.append(index)
        if len(entries) == 1:
            raise BrokenProcessPool()
        return index

    monkeypatch.setattr(pipeline, "isolated", isolated)
    assert pipeline._fresh_slot({}, 4, 1) == 4
    assert entries == [4, 4]
    entries.clear()
    with pytest.raises(BrokenProcessPool):
        pipeline._fresh_slot({}, 5, 0)
    assert entries == [5]


def test_interrupted_slot_resumes_same_case_and_cannot_drop_failure(tmp_path, monkeypatch):
    run = dict(
        root=tmp_path, identity="campaign", task="libero_classic/libero_goal/8", profile="benchmark_rgb"
    )
    index = 42
    calls = []

    def public(path, run, row):
        if path.is_dir():
            return read(path / "partial.json")
        calls.append(row["id"])
        data = dict(status="interrupted") if len(calls) == 1 else dict(status="failed", steps=14)
        write(path / "partial.json", data)
        if len(calls) == 1:
            raise KeyboardInterrupt()
        return data

    monkeypatch.setattr(slots, "_public", public)
    with pytest.raises(KeyboardInterrupt):
        slots.collect_slot(run, index, 1)
    with pytest.raises(ValueError, match="reservation"):
        slots.collect_slot(run, index, 0)
    outcome = slots.collect_slot(run, index, 1)
    assert outcome["retries"] == 1 and not outcome["resumed"] and outcome["status"] == "failed"
    assert slots.collect_slot(run, index, 1) == dict(outcome, resumed=True)
    assert calls == [outcome["case"]] * 2
    write(tmp_path / "slots/000000042/rollout-0/partial.json", dict(status="solved"))
    with pytest.raises(ValueError, match="receipt changed"):
        slots.collect_slot(run, index, 1)


def test_unconfirmed_native_action_counts_as_infrastructure(tmp_path):
    item = slots._summary(
        tmp_path, dict(public=[dict(status="uncertain_step")], private=[], row=dict(id="test"))
    )
    assert item["infrastructure"] and not item["accepted"]


@pytest.mark.parametrize(
    "mutation", ["skip", "early", "unsafe", "missing", "negative", "partial", "no_native"]
)
def test_private_transition_counter(mutation):
    items = [
        dict(
            step=t,
            progress=dict(
                completed=t // 2,
                native=t == 4,
                verdict=dict(initialization=True, goal=t == 4, process=t == 4, constraint=True),
            ),
        )
        for t in range(1, 5)
    ]
    assert _confirmed_progress(items, 2, 4) == "confirmed_transitions"
    if mutation == "skip":
        items[0]["progress"]["completed"] = 2
    if mutation == "early":
        items[2]["progress"]["completed"] = 2
    if mutation == "unsafe":
        items[1]["progress"]["verdict"]["constraint"] = False
    if mutation == "missing":
        items.pop(0)
    if mutation == "negative":
        items[0]["progress"]["completed"] = -1
    if mutation == "partial":
        items[0].pop("progress")
    if mutation == "no_native":
        items[-1]["progress"]["native"] = False
    with pytest.raises(ValueError):
        _confirmed_progress(items, 2, 4)


def test_failed_snapshot_retains_complete_denominator_for_resume(tmp_path, monkeypatch):
    from alpha_gym.data_engine.rua import pipeline, slots
    from alpha_gym.data_engine.util import read

    run = dict(root=tmp_path, profile="robot_rgbd", identity="identity")
    task = "libero_classic/libero_goal/8"
    monkeypatch.setattr(pipeline, "prepare", lambda *a, **kw: run)
    public = dict(status="failed", success=False, accepted=False)
    record = dict(row=dict(id="example"), public=[public], private=[])
    item = slots._summary(tmp_path / "000000000", record)
    monkeypatch.setattr(pipeline, "_jobs", lambda *a: [dict(item, resumed=False)])

    def fail_export(*args):
        raise ValueError("export blocked")

    monkeypatch.setattr(pipeline, "_snapshot", fail_export)
    with pytest.raises(ValueError, match="export blocked"):
        pipeline.run_batch(tmp_path, task, count=1)
    report = tmp_path / "reports/000000000-000000000-1.json"
    first = read(report)
    assert first["training"] is None and first["metrics"]["total"] == 1
    assert first["metrics"]["resumed"] == first["metrics"]["paired_success"] == 0
    monkeypatch.setattr(pipeline, "_jobs", lambda *a: [dict(item, resumed=True)])
    resumed = pipeline.run_batch(tmp_path, task, count=1, raw_only=True)
    assert resumed["metrics"]["resumed"] == 1 and read(report) == first
