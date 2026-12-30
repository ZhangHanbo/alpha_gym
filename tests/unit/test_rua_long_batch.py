"""Operator command boundaries and failure accounting without dispatching real workers."""

from __future__ import annotations

import pytest

from alpha_gym.data_engine.rua import collection, schedule
from alpha_gym.data_engine.util import read, write
from tools.rua import check_horizon, check_replay, long_batch

TASK = check_horizon.SERVICE
PROFILE = "robot_rgbd"


@pytest.fixture
def batch(tmp_path, monkeypatch):
    prefix = tmp_path / "install"
    output = tmp_path / "batch"
    prefix.mkdir()
    monkeypatch.delenv("ALPHA_GYM_RUA_RESERVE_GIB", raising=False)
    monkeypatch.setattr(check_replay, "verified_installation", lambda p: (p, {"wheel": "installed"}))

    def args(*more):
        return long_batch.arguments(
            [
                "--installation",
                str(prefix),
                "--output",
                str(output),
                "--family",
                "libero",
                "--profile",
                PROFILE,
                "--first-slot",
                "17",
                "--batch-size",
                "1",
                *more,
            ]
        )

    return args


def test_cli_counts_reserve_and_boundaries(batch, monkeypatch):
    assert batch().reserve_gib == 4
    monkeypatch.setenv("ALPHA_GYM_RUA_RESERVE_GIB", "72")
    assert batch().reserve_gib == 72
    assert batch("--reserve-gib", "120").reserve_gib == 120
    for invalid in (
        ("--batches", "0"),
        ("--first-slot", "-1"),
        ("--first-slot", "100000000"),
        ("--reserve-gib", "-3"),
        ("--verify-only", "--check"),
    ):
        with pytest.raises(SystemExit):
            batch(*invalid)


def test_reserved_space_on_missing_path_is_checked_before_creating_it(batch, monkeypatch):
    from alpha_gym.data_engine.recording import space

    monkeypatch.setattr(space, "available", lambda p: 2 * space.GIB)
    monkeypatch.setattr(collection, "collect", forbidden)
    with pytest.raises(OSError, match="reserve"):
        long_batch.run(batch("--check"))
    assert not batch().output.exists()


def test_preflight_dispatch_and_seal_have_distinct_effects(batch, monkeypatch):
    # Exercise a non-zero inherited floor before the batch root exists.
    monkeypatch.setenv("ALPHA_GYM_RUA_RESERVE_GIB", "1")
    calls = []

    def plan(root, **options):
        root.mkdir()
        jobs = [
            dict(
                task=t,
                profile=options["profile"],
                first_slot=options["first_slot"],
                batch_size=options["batch_size"],
                workers=1,
            )
            for t in options["tasks"]
        ]
        for i, job in enumerate(jobs):
            write(root / f"campaign-{i:04d}.json", dict(jobs=[job]))

    def collect(*, check=False, root, **options):
        assert options["batches"] == 1 and options["plans"] == 2
        calls.append(check)
        frozen = dict(schedule="pinned", wheel="installed")
        if check:
            return dict(**frozen, above_reserve=True)
        root.mkdir()
        write(root / "collection.json", frozen)
        return dict(failed_jobs=0, omitted_failed_slots=0, not_dispatched=0)

    monkeypatch.setattr(schedule, "schedule", plan)
    monkeypatch.setattr(collection, "collect", collect)
    monkeypatch.setattr(check_horizon, "audit", lambda *a: _proof(False))
    monkeypatch.setattr(check_replay, "check", forbidden)
    out = batch().output
    with pytest.raises(ValueError, match="No completed"):
        long_batch.run(batch("--verify-only"))
    preview = long_batch.run(batch("--check"))
    assert preview["preflight"] and preview["long_attempts"] == 1
    assert calls == [True] and not (out / "collection").exists()
    with pytest.raises(ValueError, match="Changed cohort"):
        long_batch.run(batch("--first-slot", "18"))
    assert calls == [True]
    result = long_batch.run(batch())
    assert calls == [True, True, False]
    assert result["public"] is None and result["native_states"] == result["eligible"] == 0
    assert read(out / "exclusions.json")["decisions"][0]["excluded_by"] == ["unpaired"]
    assert long_batch.run(batch("--verify-only")) == result
    assert long_batch.run(batch()) == result
    assert calls == [True, True, False, True, True]
    (out / "collection/collection.json").unlink()
    with pytest.raises(FileNotFoundError):
        long_batch.run(batch())
    assert calls.count(False) == 1


def _proof(paired):
    trial = dict(slot="000000017", reset="x", paired=paired)
    rate = dict(rates=dict(paired=dict(count=int(paired))))
    group = dict(
        profile=PROFILE,
        task=TASK,
        baseline=dict(rates=dict(paired=dict(count=0))),
        extended=dict(**rate, trials=[trial]),
    )
    return dict(first_slot=17, count=1, groups={f"{PROFILE}/{TASK}": group})


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected dispatch or replay")


def test_no_baseline_excludes_all_and_rejects_stale_evidence(tmp_path, batch, monkeypatch):
    source = tmp_path / "input"
    source.mkdir()
    write(source / "collection.json", dict(wheel="installed"))
    verify = []
    args = ("--collection", str(source))

    def native(*args, verify_only):
        verify.append(verify_only)
        track = dict(retained_last_three=True, goal_last_three=True)
        return dict(
            pairs=1, states=20, records=[dict(group=f"{PROFILE}/{TASK}", slot=17, public=track, expert=track)]
        )

    monkeypatch.setattr(collection, "collect", forbidden)
    monkeypatch.setattr(check_horizon, "audit", lambda *a: _proof(True))
    monkeypatch.setattr(check_replay, "check", native)
    out = batch().output
    assert long_batch.run(batch(*args, "--check"))["preflight"] and not verify
    receipt = long_batch.run(batch(*args))
    assert receipt["long_paired"] == 1 and receipt["controls_paired"] == 0
    assert receipt["eligible"] == 0 and receipt["public"] is None and not (out / "strict").exists()
    assert long_batch.run(batch(*args, "--verify-only")) == receipt and verify == [False, True]
    (out / "strict").mkdir()
    with pytest.raises(ValueError, match="Unexpected training"):
        long_batch.run(batch(*args, "--verify-only"))
    (out / "strict").rmdir()
    write(out / "exclusions.json", dict(selected=1))
    with pytest.raises(ValueError, match="Changed cohort or evidence"):
        long_batch.run(batch(*args, "--verify-only"))


def test_external_check_requires_matching_source_and_slots(tmp_path, batch, monkeypatch):
    def reject_range(*args):
        raise ValueError("Incomplete production range")

    source = tmp_path / "input"
    source.mkdir()
    write(source / "collection.json", dict(wheel="different"))
    monkeypatch.setattr(collection, "collect", forbidden)
    monkeypatch.setattr(check_horizon, "audit", reject_range)
    args = ("--collection", str(source), "--check")
    with pytest.raises(ValueError, match="different wheel"):
        long_batch.run(batch(*args))
    write(source / "collection.json", dict(wheel="installed"))
    with pytest.raises(ValueError, match="Incomplete production"):
        long_batch.run(batch(*args))
    assert not (batch().output / "request.json").exists()


def test_overlaps_symlinks_and_unrelated_output_are_rejected(tmp_path, batch, monkeypatch):
    monkeypatch.setattr(collection, "collect", forbidden)
    out = batch().output
    out.mkdir()
    with pytest.raises(ValueError, match="separate"):
        long_batch.run(batch("--collection", str(tmp_path)))
    with pytest.raises(ValueError, match="separate"):
        long_batch.run(batch("--collection", str(out)))
    (out / "other").write_text("keep")
    with pytest.raises(ValueError, match="empty directory"):
        long_batch.run(batch())
    (out / "plans").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="symlink"):
        long_batch.run(batch())
    assert (out / "other").read_text() == "keep"


def test_schedule_replacement_fails_before_worker(batch, monkeypatch):
    monkeypatch.setattr(collection, "collect", forbidden)
    out = batch().output
    (out / "plans").mkdir(parents=True)
    write(out / "request.json", dict(changed=True))
    with pytest.raises(ValueError, match="Changed cohort"):
        long_batch.run(batch())
    with pytest.raises(ValueError, match="Schedule does not match"):
        long_batch._collect(batch(), batch().installation, out, [TASK], [PROFILE])
