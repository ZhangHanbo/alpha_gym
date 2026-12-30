"""Do not hide controller gaps, change the training split, or split a paired draw."""

from collections import Counter

import pytest

from alpha_gym.data_engine.rua.campaign import _load
from alpha_gym.data_engine.rua.cli import main
from alpha_gym.data_engine.rua.schedule import schedule
from alpha_gym.data_engine.tasks.language import CORRECTIONS, SUFFIX
from alpha_gym.data_engine.tasks.restock import REFERENCE as RESTOCK
from alpha_gym.data_engine.tasks.service import REFERENCE as SERVICE
from alpha_gym.data_engine.tasks.upstream import ENVIRONMENTS, admission, references
from alpha_gym.data_engine.util import digest, file_hash, read

RADIO = "behavior_1k/turning_on_radio"
CONFLICT = "libero_pro/libero_10_object/6"
TEMP = "robocasa365/AdjustWaterTemperature"
CLASSIC = "libero_classic/libero_goal/8"


def test_schedule_covers_every_source_and_only_eligible_jobs(tmp_path):
    path = tmp_path / "plans"
    summary = schedule(path, profile="both", extensions=True, tasks_per_plan=9, batch_size=2, first_slot=31)
    ledger = read(path / "schedule.json")
    assert ledger.pop("sha256") == digest(ledger)
    assert ledger["summary"] == {k: v for k, v in summary.items() if k != "schedule"}
    rows = ledger["tasks"]
    assert set(rows) == set(references()) | {SERVICE, RESTOCK} | {k + SUFFIX for k in CORRECTIONS}
    assert summary["upstream"] == len(references())
    assert summary["extensions"] == 2 + len(CORRECTIONS)
    assert rows[CONFLICT]["skipped"] == "instruction_goal_conflict"
    assert rows[CONFLICT + SUFFIX]["kind"] == "corrected_instruction"
    assert rows[CONFLICT + SUFFIX]["source"] == CONFLICT
    assert rows[RESTOCK]["kind"] == rows[SERVICE]["kind"] == "long"
    assert rows[RADIO]["skipped"] == "managed_runtime_required"
    assert rows[TEMP]["selected"] == ["robot_rgbd"]
    assert rows[TEMP]["unavailable"] == ["benchmark_rgb"]
    seen = Counter()
    for name, plan in ledger["plans"].items():
        assert file_hash(path / name) == plan["sha256"]
        jobs = _load(path / name, 1, {"runtimes": ENVIRONMENTS})
        assert len(jobs) == plan["jobs"]
        assert len({j.task for j in jobs}) <= 9
        for job in jobs:
            assert rows[job.task]["campaign"] == name
            assert job.start(1) == 33
            assert job.managed is None
            seen[job.task, job.profile] += 1
    for ref, row in rows.items():
        if not (gate := admission(row["source"]))["training"]:
            assert row["skipped"] == gate["restriction"]
        if row["skipped"]:
            assert "campaign" not in row and not row["selected"]
        else:
            assert row["controller"] and row["selected"] and ref not in CORRECTIONS
    assert seen == Counter((ref, p) for ref, row in rows.items() for p in row["selected"])
    assert dict(Counter(p for _, p in seen)) == summary["jobs_by_profile"]
    assert summary["slots_per_batch"] == 2 * len(seen)


def test_reordered_subset_stable_and_managed_is_scoped(tmp_path):
    profile = tmp_path / "managed.json"
    profile.write_text("{}")
    for name, tasks in [("a", [RADIO, CLASSIC]), ("b", [CLASSIC, RADIO])]:
        path = tmp_path / name
        schedule(path, tasks=tasks, profile="both", tasks_per_plan=1, managed=profile)
        plans = sorted(path.glob("campaign-*.json"))
        assert len(plans) == 2
        for cfg in plans:
            first, second = _load(cfg, 0, {"runtimes": ("host", "libero_classic")})
            assert first.task == second.task
            assert first.profile != second.profile
            assert (
                first.managed == second.managed == (str(profile.resolve()) if first.task == RADIO else None)
            )
    assert read(tmp_path / "a/schedule.json") == read(tmp_path / "b/schedule.json")


def test_cli_keeps_empty_exclusion_ledger(tmp_path):
    path = tmp_path / "empty"
    args = ["schedule", "--output", str(path), "--task", TEMP, "--profile", "benchmark_rgb"]
    assert main(args) == 4
    assert read(path / "schedule.json")["summary"]["counts"] == {"profile_unavailable": 1}
    assert not list(path.glob("campaign-*.json"))
    assert main(args) == 2


@pytest.mark.parametrize(
    "options",
    [
        dict(tasks=[SERVICE]),
        dict(tasks=[CLASSIC, CLASSIC]),
        dict(tasks=[]),
        dict(environments=["libero_classic"], tasks=[TEMP]),
        dict(tasks=[TEMP], profile="rgb"),
        dict(tasks=[RADIO], batch_size=0),
        dict(tasks=[TEMP], workers=True),
        dict(tasks=[TEMP], teacher_attempts=4),
        dict(tasks=[TEMP], tasks_per_plan=-1),
        dict(tasks=[TEMP], first_slot=99_999_999, batch_size=2),
    ],
)
def test_invalid_selection_publishes_nothing(tmp_path, options):
    with pytest.raises(ValueError):
        schedule(tmp_path / "plans", **options)
    assert not list(tmp_path.iterdir())


def test_finite_managed_range_and_broken_links_are_not_overwritten(tmp_path):
    profile = tmp_path / "managed.json"
    profile.write_text("{}")
    output = tmp_path / "plans"
    with pytest.raises(ValueError, match="population"):
        schedule(
            output, tasks=[CLASSIC, RADIO], tasks_per_plan=1, first_slot=271, batch_size=2, managed=profile
        )
    assert list(tmp_path.iterdir()) == [profile]
    output.symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError):
        schedule(output, tasks=[CLASSIC])
    assert output.is_symlink() and not output.exists()
