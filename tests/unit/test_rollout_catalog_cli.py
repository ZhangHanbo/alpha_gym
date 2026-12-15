"""All portable discovery and migration commands run without a simulator."""

import io
import json

import pytest

import alpha_gym as gym
from alpha_gym.envs.rollout import main


def _command(*args):
    stream = io.StringIO()
    assert main(list(args), output=stream) == 0
    return stream.getvalue()


def _records(text):
    return [gym.Case.from_record(json.loads(line)) for line in text.splitlines()]


def test_discover_canonical_ids_protocols_and_aliases():
    assert json.loads(_command("--list-envs")) == gym.list_envs()
    assert json.loads(_command("--list-benchmarks")) == gym.list_benchmarks()
    for name in ("robocasa365", "robocasa365/v1", "benchmark.robocasa365"):
        args = ("--env", name, "--split", "pretrain")
        assert json.loads(
            _command(*args, "--list-tasks", "--task-options", '{"task_set":"target50"}')
        ) == gym.list_tasks("robocasa365/v1", task_set="target50")
        assert json.loads(_command(*args, "--list-instances", "--task", "OpenDrawer")) == list(range(50))
        resolved = json.loads(_command(*args, "--task", "OpenDrawer", "--resolve", "--instance", "0"))
        assert (
            resolved
            == gym.resolve_case("robocasa365/v1", task="OpenDrawer", split="pretrain", instance=0).record()
        )


def test_export_cases_in_offline_order_and_refuse_overwrite(tmp_path):
    output = tmp_path / "kitchens.jsonl"
    args = ("--env", "robocasa365/v1", "--task", "OpenDrawer", "--split", "pretrain", "--export-cases")
    assert _command(*args, str(output)) == ""
    saved = output.read_text()
    cases = _records(saved)
    assert [case.instance for case in cases] == list(range(50))
    assert len({case.seed for case in cases}) == 50
    assert saved == _command(*args)
    with pytest.raises(SystemExit):
        _command(*args, "--output", str(output))
    assert output.read_text() == saved


def test_export_honors_filter_single_instance_and_seed():
    options = '{"task_set":"composite_seen"}'
    cases = _records(
        _command("--export-cases", "--env", "robocasa365/v1", "--task-options", options, "--instance", "49")
    )
    assert [case.task_id for case in cases] == gym.list_tasks("robocasa365/v1", task_set="composite_seen")
    assert all(case.instance == 49 for case in cases)
    exploration = _records(
        _command("--export-cases", "--env", "robocasa365", "--task", "AddToSoupPot", "--seed", "134")
    )
    assert len(exploration) == 1 and exploration[0].seed == 134 and exploration[0].protocol_id is None


def test_protocol_exports_default_to_reporting_instances():
    args = ("--env", "behavior_1k/2026", "--task", "assembling_gift_baskets")
    instances = json.loads(_command(*args, "--list-instances", "--task-options", '{"split":"public_test"}'))
    assert instances == list(range(10))
    assert [case.instance for case in _records(_command(*args, "--export-cases"))] == instances


def test_export_composition_dev_and_empty_filters():
    cases = _records(_command("--export-cases", "--env", "franka_dual_pnp_compose/v1", "--split", "dev"))
    assert len(cases) == 120
    assert all(case.split == "dev" and case.instance in range(5) for case in cases)
    with pytest.raises(SystemExit):
        _command("--export-cases", "--env", "robocasa365", "--task-options", '{"search":"no-such-task"}')


def test_migration_previews_and_writes_v2_without_overwriting(tmp_path):
    source, target = tmp_path / "v1.jsonl", tmp_path / "v2.jsonl"
    rows = [
        {
            "schema": "alpha_gym_case/v1",
            "env_id": "playground.franka",
            "task_id": "block_transfer",
            "seed": 9,
            "options": {"direction": "right_to_left"},
        },
        {
            "env_id": "benchmark.robocasa365",
            "task_id": "OpenDrawer",
            "seed": 11,
            "options": {"split": "pretrain"},
        },
    ]
    before = "\n".join(json.dumps(row) for row in rows)
    source.write_text(before)
    args = ("--migrate", str(source))
    preview = _command(*args, "--dry-run", "--output", str(target))
    assert not target.exists()
    assert _records(preview) == [gym.Case.from_record(row) for row in rows]
    array = tmp_path / "array.json"
    array.write_text(json.dumps(rows, indent=2))
    assert _command("--migrate", str(array)) == preview
    array.write_text(json.dumps(rows[0], indent=2))
    assert _records(_command("--migrate", str(array))) == [gym.Case.from_record(rows[0])]
    assert _command(*args, "--output", str(target)) == ""
    assert target.read_text() == preview
    with pytest.raises(SystemExit):
        _command(*args, "--output", str(source))
    assert source.read_text() == before


def test_bad_migration_emits_no_partial_result(tmp_path, capsys):
    source, target = tmp_path / "v1.jsonl", tmp_path / "v2.jsonl"
    source.write_text(
        '{"env_id":"playground.flexiv","task_id":"free_play"}\n'
        '{"env_id":"playground.flexiv","task_id":"free_play","options":{"endpoint":"secret"}}\n'
    )
    with pytest.raises(SystemExit):
        _command("--migrate", str(source), "--output", str(target))
    assert not target.exists()
    assert "line 2" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args",
    [
        ("--list-instances", "--env", "robocasa365"),
        ("--resolve", "--env", "robocasa365", "--task", "OpenDrawer", "--options", '{"endpoint":"secret"}'),
        (
            "--resolve",
            "--env",
            "libero_pro",
            "--task",
            "libero_goal_swap/0",
            "--instance",
            "0",
            "--options",
            '{"instance":0}',
        ),
        ("--resolve", "--env", "dual_franka", "--task", "free_play", "--runtime-options", '{"timeout":5}'),
        ("--export-cases", "--env", "robocasa365/v1", "--task", "AddToSoupPot"),
    ],
)
def test_invalid_selections_are_rejected(args):
    with pytest.raises(SystemExit):
        _command(*args)


@pytest.mark.parametrize("scope, count", [("selected", 1), ("all", 50)])
def test_export_scope_matches_dashboard_and_public_catalog(scope, count):
    from alpha_gym.dashboard.catalog import export

    name, task = "libero_pro", "libero_goal_task/0"
    records = list(gym.iter_cases(name, task=task, instance=17, scope=scope))
    assert len(records) == count
    assert records == _records(
        _command("--export-cases", "--env", name, "--task", task, "--instance", "17", "--scope", scope)
    )
    assert [case.record() for case in records] == list(export(name, task, {"instance": 17}, scope=scope))
    assert [c.instance for c in records] == ([17] if count == 1 else list(range(50)))


def test_scope_is_explicit_and_fixed_resets_are_not_replicated():
    task = "libero_goal_task/0"
    for scope in ("selected", "all"):
        cases = list(gym.iter_cases("libero_pro", task=task, init_mode="seeded", seed=17, scope=scope))
        assert len(cases) == 1 and cases[0].instance is None and cases[0].seed == 17
    assert len(list(gym.iter_cases("dual_franka", task="block_transfer"))) == 1
    with pytest.raises(ValueError, match="scope"):
        list(gym.iter_cases("libero_pro", task=task, scope="sample"))
    with pytest.raises(ValueError, match="Conflicting"):
        list(gym.iter_cases("robocasa365", task_options={"split": "target"}, split="pretrain"))
    with pytest.raises(SystemExit):
        _command("--list-envs", "--scope", "all")
