"""Multi-runtime validation and preservation of negative outcomes."""

from __future__ import annotations

import errno
from pathlib import Path
from types import SimpleNamespace

import pytest

from alpha_gym.data_engine.rua import campaign
from alpha_gym.data_engine.util import read, write
from tools.rua.launch import select

CLASSIC = "libero_classic/libero_goal/8"
PRO = "libero_pro/libero_goal_lan/8"


@pytest.mark.parametrize(
    "args,expected",
    [
        (["run", "--root", "libero_pro/a", CLASSIC], "libero_classic"),
        (["prepare", "--bundle", CLASSIC, PRO, "--root", "robocasa365/a"], "libero_pro"),
        (["run", "--root=libero_pro/x", "robocasa365/CloseDrawer"], "robocasa365"),
        (["run", "--managed", "profile", "behavior_1k/turning_on_radio"], "host"),
        (["catalog", "--task", PRO], "host"),
        (["verify", "libero_classic/set"], "host"),
        (["run", "--help"], "host"),
    ],
)
def test_launcher_routes_only_positional_task(args, expected):
    assert select(args) == expected


@pytest.fixture
def invocation(tmp_path):
    prefix = tmp_path / "install"
    config = tmp_path / "campaign.json"
    write(
        prefix / "deployment.json",
        dict(
            schema="alpha_gym.rua.deploy/v1",
            wheel="wheel",
            prefix=str(prefix),
            runtimes={"host": {}, "libero_classic": {}, "libero_pro": {}},
        ),
    )
    launcher = prefix / "rua"
    launcher.touch()
    jobs = [
        dict(task=CLASSIC, batch_size=3, profile="benchmark_rgb", first_slot=4),
        dict(task=PRO, batch_size=2, workers=2),
    ]
    write(config, dict(schema=campaign.SCHEMA, jobs=jobs))
    return dict(
        config=config, launcher=launcher, root=tmp_path / "data", start_batch=2, batches=2, reserve_gib=0
    )


def test_validate_before_creating_roots_and_finite_bounds(invocation):
    result = campaign.campaign(**invocation, check=True)
    assert not invocation["root"].exists() and result["slots"] == 10
    classic, pro = result["commands"]
    assert classic[classic.index("--start") + 1] == "10"
    assert pro[pro.index("--start") + 1] == "4"
    with pytest.raises(ValueError):
        campaign.campaign(**(invocation | dict(batches=0)), check=True)
    assert not invocation["root"].exists()


@pytest.mark.parametrize("change", ["duplicate", "heldout", "zero", "extra", "missing", "alias", "escape"])
def test_reject_invalid_plan_before_running(change, invocation):
    config = invocation["config"]
    doc = read(config)
    if change == "duplicate":
        doc["jobs"].append(doc["jobs"][0])
    if change == "heldout":
        doc["jobs"][0].update(first_slot=99999999)
    if change == "zero":
        doc["jobs"][0].update(batch_size=0)
    if change == "extra":
        doc["jobs"][0].update(script="exit")
    if change == "missing":
        doc["jobs"][0].update(bundle="missing.json")
    if change == "alias":
        doc["jobs"][0].update(task="madeup/1")
    if change == "escape":
        doc["jobs"][0].update(task="libero_classic/../../other")
    write(config, doc)
    with pytest.raises((ValueError, TypeError, OSError)):
        campaign.campaign(**invocation)
    assert not invocation["root"].exists()


def test_failed_environment_does_not_block_another(invocation, monkeypatch):
    seen = []

    def invoke(launcher, root, batch, job, reserve_gib):
        assert reserve_gib == invocation["reserve_gib"]
        seen.append((batch, job.task))
        return dict(
            code=2 if job.task == CLASSIC else 0, metrics=dict(paired_success=0 if job.task == CLASSIC else 1)
        )

    monkeypatch.setattr(campaign, "_invoke", invoke)
    result = campaign.campaign(**invocation)
    assert seen == [(2, CLASSIC), (2, PRO), (3, PRO)]
    assert len(result["failed"]) == 1 and result["paired"] == 2 and result["expected_jobs"] == 4
    assert Path(result["report"]).is_file()
    altered = read(invocation["config"])
    altered["jobs"][0]["first_slot"] += 1
    write(invocation["config"], altered)
    with pytest.raises(ValueError, match="configuration"):
        campaign.campaign(**invocation)


def test_disk_reserve_blocks_before_job(invocation, monkeypatch):
    monkeypatch.setattr(campaign, "_invoke", lambda *a: pytest.fail("below reserve"))
    with pytest.raises(OSError, match="disk reserve"):
        campaign.campaign(**(invocation | dict(reserve_gib=10**8)))


def test_low_space_preflight_is_read_only_and_worker_stop_blocks_later_jobs(invocation, monkeypatch):
    args = dict(invocation, reserve_gib=7)
    monkeypatch.setattr(campaign.shutil, "disk_usage", lambda _: SimpleNamespace(free=6 * 2**30))
    status = campaign.campaign(**args, check=True)
    assert not status["above_reserve"] and status["free_bytes"] == 6 * 2**30
    assert not invocation["root"].exists()
    expected = status["commands"][0]
    assert expected[expected.index("--reserve-gib") + 1] == "7"
    calls = []

    def interrupt(argv, **kwargs):
        calls.append(argv[1:])
        return SimpleNamespace(returncode=5)

    monkeypatch.setattr(campaign.shutil, "disk_usage", lambda _: SimpleNamespace(free=8 * 2**30))
    monkeypatch.setattr(campaign.subprocess, "run", interrupt)
    with pytest.raises(OSError, match="disk reserve") as exc:
        campaign.campaign(**args)
    assert exc.value.errno == errno.ENOSPC
    assert calls == [expected]
    assert not (invocation["root"] / "reports").exists()


@pytest.mark.parametrize("n", [0, -1, 1.0, True, 5])
def test_pairs_must_be_reachable_for_every_job(invocation, n):
    with pytest.raises(ValueError, match="Pair target"):
        campaign.campaign(**invocation, min_pairs=n, check=True)
    assert not invocation["root"].exists()


def test_quota_early_stop_is_per_job_and_preserves_zero_pair_result(invocation, monkeypatch):
    attempted = []

    def invoke(launcher, root, batch, job, reserve_gib):
        attempted.append((batch, job.task, job.start(batch)))
        pairs = 3 if job.task == CLASSIC else (0 if batch == 2 else 2)
        return dict(code=0 if pairs else 4, metrics=dict(paired_success=pairs))

    monkeypatch.setattr(campaign, "_invoke", invoke)
    args = dict(invocation, min_pairs=2, batches=4)
    check = campaign.campaign(**args, check=True)
    assert check["slots"] == 20 and check["min_pairs_per_job"] == 2
    assert not invocation["root"].exists()
    expected = [(2, CLASSIC, 10), (2, PRO, 4), (3, PRO, 6)]
    for iteration in (1, 2):
        result = campaign.campaign(**args)
        assert attempted == expected * iteration
        assert sorted(result["paired_by_job"].values()) == [2, 3]
        assert not result["shortfalls"] and not result["failed"]
        assert result["paired"] == 5 and result["jobs"][1]["code"] == 4
        assert read(Path(result["report"]))["jobs"] == result["jobs"]
    later = campaign.campaign(**dict(args, start_batch=4, batches=1))
    assert attempted[-2:] == [(4, CLASSIC, 16), (4, PRO, 8)]
    assert later["paired"] == 5


def test_quota_cap_and_exit_status(invocation, monkeypatch):
    from alpha_gym.data_engine.rua.cli import main

    def invoke(launcher, root, batch, job, reserve_gib):
        return dict(code=0, metrics=dict(paired_success=2 if job.task == CLASSIC else 1))

    monkeypatch.setattr(campaign, "_invoke", invoke)
    result = campaign.campaign(**invocation, min_pairs=3)
    assert list(result["shortfalls"].values()) == [1]
    assert result["paired"] == 6 and not result["failed"]
    args = [
        "campaign",
        str(invocation["config"]),
        "--launcher",
        str(invocation["launcher"]),
        "--root",
        str(invocation["root"]),
        "--start-batch",
        "2",
        "--batches",
        "2",
        "--reserve-gib",
        "0",
        "--min-pairs",
    ]
    assert main([*args, "3"]) == 4
    assert main([*args, "2"]) == 0


@pytest.mark.parametrize("reported", [-1, True, 4])
def test_invalid_supervisor_pair_count(invocation, monkeypatch, reported):
    def invoke(*args):
        return dict(code=0, metrics=dict(paired_success=reported))

    monkeypatch.setattr(campaign, "_invoke", invoke)
    with pytest.raises(ValueError, match="paired success"):
        campaign.campaign(**invocation, min_pairs=1)
