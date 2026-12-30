"""Pilot traces are disposable, checked independently, and never admitted as production."""

from argparse import Namespace

import pytest

from alpha_gym.data_engine.rua import pilot as diagnostics
from alpha_gym.data_engine.util import read, write
from tools.rua import check_pilots
from tools.rua.launch import select

TASK = "libero_classic/libero_90/88"
PRO = "libero_pro/libero_10_object/9"


def test_abi_selected_before_pilot_task():
    assert select(["pilot", "--ordinal", "1", "--root", "libero_pro/data", TASK]) == "libero_classic"
    assert select(["pilot", "--profile", "robot_rgbd", "robocasa365/TurnSinkSpout"]) == "robocasa365"


@pytest.mark.parametrize("ordinal", [-1, 4, 8, 24, 28, True, 1.25])
def test_held_out_and_non_pilot_ordinals_fail_before_simulation(tmp_path, ordinal):
    with pytest.raises(ValueError, match="ordinal"):
        diagnostics.pilot(TASK, tmp_path / "scratch", ordinal=ordinal)
    assert not (tmp_path / "scratch").exists()


def test_inconsistent_prompt_and_unbound_sensor_are_refused(tmp_path):
    with pytest.raises(ValueError, match="@language"):
        diagnostics.pilot(PRO, tmp_path)
    with pytest.raises(ValueError, match="controller"):
        diagnostics.pilot("robocasa365/TurnSinkSpout", tmp_path, profile="benchmark_rgb")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("teacher_ok", [True, False])
def test_public_runs_without_a_witness_and_scratch_is_scoped(tmp_path, monkeypatch, teacher_ok):
    marker = tmp_path / "keep"
    marker.write_text("user")
    seen = []

    def public(row, root, profile, reset, instruction):
        assert row["role"] == "pilot" and reset == "same"
        assert "on the right" in instruction
        seen.append(profile)
        (root / "transient").write_bytes(b"test")
        return dict(success=profile == "benchmark_rgb")

    monkeypatch.setattr(diagnostics, "_public", public)
    monkeypatch.setattr(diagnostics, "_teacher", lambda *a: (dict(success=teacher_ok), "same"))
    result = diagnostics.pilot(TASK, tmp_path)
    assert result["role"] == "pilot" and set(seen) == set(check_pilots.PROFILES)
    assert result["paired"] == (["benchmark_rgb"] if teacher_ok else [])
    assert list(tmp_path.iterdir()) == [marker]


def test_rejected_reset_does_not_dispatch(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "_teacher", lambda *a: (dict(success=False, status="rejected"), None))
    monkeypatch.setattr(diagnostics, "_public", lambda *a: pytest.fail("unexpected dispatch"))
    result = diagnostics.pilot(TASK, tmp_path)
    assert not result["public"] and not result["paired"] and not list(tmp_path.iterdir())


def test_teacher_replay_is_required(tmp_path, monkeypatch):
    row = diagnostics._record(TASK, 3, "train")
    write(
        tmp_path / "private/teacher/plan.json",
        dict(row=row, reset=dict(safe=True, physical_digest="same", cross_edition_checked=True)),
    )
    monkeypatch.setattr(diagnostics, "evaluate_teacher", lambda *a, **kw: dict(success=True, status="solved"))
    monkeypatch.setattr(diagnostics, "replay_teacher", lambda *a: False)
    with pytest.raises(ValueError, match="replay"):
        diagnostics._teacher(row, tmp_path, 1)


def test_catalogue_excludes_evaluation_and_keeps_annotations_separate():
    available = dict(training=True, controller="bowl", profiles=["robot_rgbd"])
    catalog = {
        "tasks": {
            TASK: available,
            PRO: dict(
                training=True,
                profiles=[],
                training_annotation=dict(ref=PRO + "@language", controller="cup", profiles=["benchmark_rgb"]),
            ),
            "excluded": dict(training=False, profiles=["benchmark_rgb"]),
            "unbound": dict(training=True, profiles=[]),
        }
    }
    jobs = list(check_pilots._jobs(catalog, None))
    assert [j["task"] for j in jobs] == [TASK, PRO + "@language"]
    assert list(check_pilots._jobs(catalog, "benchmark_rgb")) == jobs[1:]
    assert list(check_pilots._jobs(catalog, None, controller="bowl")) == jobs[:1]
    assert list(check_pilots._jobs(catalog, None, controller="cup", tasks=[PRO + "@language"])) == jobs[1:]
    for tasks in ([TASK, TASK], [PRO], [TASK, "excluded"], ["unbound"], ["missing"]):
        with pytest.raises(ValueError):
            list(check_pilots._jobs(catalog, None, tasks=tasks))
    with pytest.raises(ValueError):
        list(check_pilots._jobs(catalog, "benchmark_rgb", tasks=[TASK]))
    totals = check_pilots._summary(
        jobs,
        [
            dict(teacher=dict(status="rejected", success=False), public={}, paired=[]),
            dict(
                teacher=dict(status="solved", success=True),
                public={"benchmark_rgb": dict(success=True)},
                paired=["benchmark_rgb"],
            ),
        ],
    )
    assert totals["upstream"]["reset_rejected"] == 1 and totals["upstream"]["paired_any_profile"] == 0
    assert totals["annotation"]["benchmark_rgb_paired"] == 1


def test_crashes_do_not_shrink_profile_denominators():
    job = dict(task=TASK, annotation=False, profiles=list(check_pilots.PROFILES))
    counts = check_pilots._summary([job], [dict(error="deadline")])["upstream"]
    assert counts["tasks"] == counts["errors"] == 1
    for profile in job["profiles"]:
        assert counts[profile + "_eligible"] == 1
        assert counts[profile + "_paired"] == 0


def test_grid_resume_pins_plan_and_rejects_report_changes(tmp_path, monkeypatch):
    launcher = tmp_path / "rua"
    launcher.touch()
    write(tmp_path / "deployment.json", dict(wheel="version"))
    args = Namespace(
        launcher=launcher,
        root=tmp_path / "tests",
        ordinal=3,
        teacher_attempts=1,
        environment="libero_classic",
        profile=None,
        task=[],
        controller=None,
    )
    monkeypatch.setattr(
        check_pilots.subprocess,
        "check_output",
        lambda *a, **k: (
            b'{"tasks":{"libero_classic/libero_90/88":{"profiles":["robot_rgbd"],"training":true}}}'
        ),
    )
    calls = []

    def invoke(*args):
        calls.append(1)
        return dict(teacher=dict(success=False, status="rejected"), public={}, paired=[])

    monkeypatch.setattr(check_pilots, "_invoke", invoke)
    assert check_pilots.check(args) == check_pilots.check(args)
    assert calls == [1]
    entry = args.root / "task-0000.json"
    write(entry, dict(read(entry), result={"paired": ["robot_rgbd"]}))
    with pytest.raises(ValueError, match="receipt"):
        check_pilots.check(args)
    args.ordinal = 0
    with pytest.raises(ValueError, match="population"):
        check_pilots.check(args)
