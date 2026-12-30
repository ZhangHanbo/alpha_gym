"""Exercise the installed coordinator contract without running a native simulator."""

import json
from pathlib import Path

import pytest

from alpha_gym.data_engine.rua import campaign, cli, collection, corpus, receipts
from alpha_gym.data_engine.rua.schedule import schedule
from alpha_gym.data_engine.util import digest, read, write

TASKS = ["libero_classic/libero_goal/8", "libero_pro/libero_goal_lan/8"]


@pytest.fixture
def example(tmp_path, monkeypatch):
    launcher = tmp_path / "install" / "rua"
    write(
        launcher.parent / "deployment.json",
        dict(
            schema="alpha_gym.rua.deploy/v1",
            prefix=str(launcher.parent),
            wheel="fixture",
            runtimes={"host": {}, "libero_classic": {}, "libero_pro": {}},
        ),
    )
    launcher.touch()
    schedule(tmp_path / "plans", tasks=TASKS, tasks_per_plan=1, profile="both", batch_size=2)
    root = tmp_path / "collection"
    outputs = []
    codes = {}

    def invoke(binary, folder, batch, job, reserve):
        assert binary == launcher and reserve == 0
        code = codes.get((job.profile, batch), 0)
        start = job.start(batch)
        result = dict(task=job.task, profile=job.profile, batch=batch, start=start, count=2, code=code)
        if code in (0, 3, 4):
            report = folder / "jobs" / job.key / "reports" / f"{start:09d}-{start + 1:09d}-1.json"
            items = [
                dict(accepted=code != 4 and i == 0, teacher_success=True, infrastructure=code == 3 and i == 1)
                for i in range(2)
            ]
            metrics = dict(total=2, paired_success=int(code != 4))
            write(report, dict(task=job.task, profile=job.profile, items=items, metrics=metrics))
            result.update(report=str(report), metrics=metrics)
        write(folder / "batches" / f"{batch:08d}" / f"{job.key}.json", result)
        return result

    def publish(paths, output, *, pairs_only):
        assert pairs_only
        outputs.append(output)
        write(output / "manifest.json", paths)

    def compare(output, paths):
        assert read(output / "manifest.json") == paths
        return {"pairs": sum(read(p)["metrics"]["paired_success"] for p in paths)}

    monkeypatch.setattr(campaign, "_invoke", invoke)
    monkeypatch.setattr(collection, "assemble", publish)
    monkeypatch.setattr(collection, "compare", compare)
    monkeypatch.setattr(collection, "verified_report", lambda p: read(p)["items"])
    options = dict(
        schedule=tmp_path / "plans/schedule.json",
        root=root,
        launcher=launcher,
        reserve_gib=0,
    )
    return options, outputs, codes


def test_preflight_is_read_only_and_all_plans_are_checked_before_dispatch(example):
    args, outputs, _ = example
    result = collection.collect(**args, plans=2, check=True, batches=3)
    assert result["slots"] == 24 and result["above_reserve"] and not args["root"].exists()
    plan = args["schedule"].with_name("campaign-0001.json")
    plan.write_text("{}")
    with pytest.raises(ValueError, match="Changed plan"):
        collection.collect(**args, plans=2)
    assert not outputs and not args["root"].exists()


def test_minimum_targets_and_resumable_verification(example, monkeypatch):
    args, outputs, codes = example
    codes["benchmark_rgb", 0] = 4
    result = collection.collect(**args, plans=2, batches=3, min_pairs=1)
    assert result["attempts"] == 12 and result["paired"] == 4 and result["not_dispatched"] == 12
    assert not result["failed_jobs"] and not result["below_target"]
    assert len(outputs) == 2
    for shard in result["shards"]:
        receipt = read(shard["receipt"])
        assert receipt.pop("sha256") == digest(receipt)
        assert receipt["alignment"]["pairs"] == 2
        assert len(list(corpus._reports(Path(receipt["campaign"])))) == 3
    assert collection.collect(**args, plans=2, batches=3, min_pairs=1) == result
    assert len(outputs) == 2
    monkeypatch.setattr(collection, "compare", lambda *args: {"pairs": 3})
    with pytest.raises(ValueError, match="Wrong number"):
        collection.collect(**args, plans=2, batches=3, min_pairs=1)


def test_partial_failure_remains_visible_and_recovery_cannot_replace_a_shard(example):
    args, outputs, codes = example
    codes["benchmark_rgb", 0] = 3
    result = collection.collect(**args, batches=2)
    assert result["attempts"] == 4 and result["omitted_failed_slots"] == 2
    assert result["paired"] == 2 and result["failed_jobs"] == 1 and result["not_dispatched"] == 2
    shard = result["shards"][0]
    assert len(shard["reports"]) == 2
    assert all("robot_rgbd" in r for r in shard["reports"])
    with pytest.raises(ValueError, match="Incomplete"):
        list(corpus._reports(Path(shard["campaign"])))
    codes.clear()
    recovered = collection.collect(**args, batches=2)
    assert recovered["paired"] == 4 and recovered["attempts"] == 8
    assert len(outputs) == 2 and outputs[0] != outputs[1] and outputs[0].exists()


@pytest.mark.parametrize(
    "mutation", ["truncated", "duplicate", "status", "assignment", "count", "goal", "renamed", "items"]
)
def test_incomplete_or_modified_interval_fails_before_any_data_is_exported(example, mutation):
    args, _, _ = example
    result = collection.collect(**args, batches=2)
    path = Path(result["shards"][0]["campaign"])
    doc = read(path)
    jobs = doc["jobs"]
    if mutation == "truncated":
        jobs.pop()
        doc["paired"] -= 1
    elif mutation == "duplicate":
        jobs[1] = jobs[0]
    elif mutation == "status":
        jobs[0]["code"] = 2
    elif mutation == "assignment":
        jobs[0]["batch"] = False
    elif mutation == "count":
        doc["paired"] += 1
    elif mutation == "goal":
        doc["min_pairs_per_job"] = 2
    elif mutation == "renamed":
        path = path.with_name("summary.json")
    else:
        source = Path(jobs[0]["report"])
        data = read(source)
        data["items"][0]["accepted"] = False
        write(source, data)
    write(path, doc)
    with pytest.raises(ValueError):
        receipts.review(path)


def test_cli_accounts_for_empty_failures_and_zero_yield(example, capfd):
    args, outputs, codes = example
    command = [
        "collect",
        str(args["schedule"]),
        "--root",
        str(args["root"]),
        "--launcher",
        str(args["launcher"]),
        "--reserve-gib",
        "0",
    ]
    codes["benchmark_rgb", 0] = codes["robot_rgbd", 0] = 4
    assert cli.main(command) == 4
    result = json.loads(capfd.readouterr().out)
    assert result["attempts"] == 4 and result["paired"] == 0 and result["below_target"] == 2
    assert "corpus" not in result["shards"][0] and not outputs
    codes["robot_rgbd", 0] = 2
    assert cli.main(command) == 3
    result = json.loads(capfd.readouterr().out)
    assert result["omitted_failed_slots"] == 2 and result["failed_jobs"] == 1


def test_reject_bad_pins_nested_outputs_and_out_of_range(example):
    args, _, _ = example
    for opts in [
        dict(plans=3),
        dict(first_plan=-1),
        dict(plans=0),
        dict(root=args["schedule"].parent / "nested"),
    ]:
        with pytest.raises(ValueError):
            collection.collect(**(args | opts), check=True)
    write(args["root"] / "collection.json", dict(schedule="wrong"))
    with pytest.raises(ValueError, match="wheel changed"):
        collection.collect(**args)
    doc = read(args["schedule"])
    doc["options"]["batch_size"] = 10
    write(args["schedule"], doc)
    with pytest.raises(ValueError, match="Changed schedule"):
        collection.collect(**args)
