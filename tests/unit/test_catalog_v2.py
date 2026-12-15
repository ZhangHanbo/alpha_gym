"""Portable identities, native boundaries and offline selection."""

import json
import subprocess
import sys
from collections import Counter
from hashlib import sha256

import pytest

import alpha_gym as gym
from alpha_gym.catalog import COMPOSE, rows, task_entry
from alpha_gym.catalog.mobile import from_manifest
from alpha_gym.dashboard.catalog import export, profiles, resolve
from alpha_gym.envs.cases import Case as LegacyCase


def test_offline_discovery_imports_no_engines():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import alpha_gym as gym
for name in [*gym.list_envs(), *gym.list_benchmarks()]:
    tasks = gym.list_tasks(name)
    assert tasks and len(tasks) == len(set(tasks))
    gym.resolve_case(name,task=tasks[0])
assert not set(sys.modules).intersection(
    {"pybullet", "libero", "robocasa", "mujoco", "omnigibson", "isaacsim", "grpc", "torch"}
)
""",
        ],
        check=True,
    )


def test_case_namespace_and_selection_population():
    assert gym.list_envs(kind="playground") == ["dual_franka", "dual_flexiv", "autolife"]
    assert len(gym.list_benchmarks()) == 5
    assert len(set(gym.list_tasks("dual_franka"))) == 260
    for name, count in [
        ("libero_classic", 130),
        ("libero_pro", 160),
        ("robocasa365", 365),
        ("behavior_1k", 100),
    ]:
        tasks = gym.list_tasks(name)
        assert len(set(tasks)) == count
        for task in tasks:
            instances = gym.list_instances(name, task=task)
            for i in {instances[0], instances[-1]} if instances else {None}:
                item = gym.resolve_case(name, task=task, instance=i)
                assert gym.Case.from_record(json.loads(json.dumps(item.record()))) == item
    assert Counter(t["suite"] for t in rows("libero_classic")) == {
        "spatial": 10,
        "object": 10,
        "goal": 10,
        "10": 10,
        "90": 90,
    }
    for suite in ["long", "spatial", "object", "goal"]:
        for perturbation in ["task", "object", "language", "position"]:
            assert len(gym.list_tasks("libero_pro", suite=suite, perturbation=perturbation)) == 10
    selected = "libero_goal_task/0"
    assert "bottom" in task_entry("libero_pro", selected)["label"]
    assert selected in gym.list_tasks("libero_pro", search="bottom drawer")
    assert len(gym.list_tasks("robocasa365/v1")) == 317
    assert len(gym.list_tasks("robocasa365", task_set="target50")) == 50
    assert len(gym.list_tasks("robocasa365", task_set="pretrain300")) == 300


def test_remote_train_starts_and_public_reporting_are_distinct():
    tasks = rows("behavior_1k")
    assert Counter(x["train_start"] for x in tasks) == {0: 50, 1: 50}
    assert len({x["scene"] for x in tasks}) == 7
    for row in tasks:
        task = row["id"]
        base = row["train_start"]
        assert gym.list_instances("behavior_1k", task=task, split="train") == list(range(base, base + 300))
        assert gym.list_instances("behavior_1k", task=task) == list(range(20))
        assert gym.list_instances("behavior_1k/2026", task=task) == list(range(10))
        assert resolve("behavior_1k", task, {}).instance == 10
        assert resolve("behavior_1k", task, {}).protocol_id is None
        assert gym.resolve_case("behavior_1k/2026", task=task).instance == 0
        with pytest.raises(ValueError):
            gym.resolve_case("behavior_1k", task=task, split="train", instance=base + 300)
        with pytest.raises(ValueError):
            gym.resolve_case("behavior_1k/2026", task=task, instance=10)


def test_verified_case_and_alias_roundtrip():
    task = "libero_goal_task/0"
    case = gym.resolve_case("libero_pro", task=task, instance=17)
    assert gym.Case.from_record(LegacyCase("benchmark.libero_pro", task, {"instance": 17}).record()) == case
    assert case.bind(source_root="/runtime").record() == case.record()
    with pytest.raises(ValueError):
        gym.Case.from_record(dict(case.record(), manifest_sha256="0" * 64))
    with pytest.raises(ValueError):
        gym.Case.from_record(dict(case.record(), options={"endpoint": "localhost:8000"}))
    for wrong in (True, -1, 50, "17", 1.25):
        with pytest.raises(ValueError):
            gym.resolve_case("libero_pro", task=task, instance=wrong)
    with pytest.raises(ValueError):
        gym.resolve_case("libero_pro/v1", task=task, init_mode="seeded")
    with pytest.raises(ValueError):
        gym.resolve_case("libero_pro/v1", task=task, camera_width=123)
    for changes in ({"seed": 3}, {"instance": 18}, {"split": "train"}):
        identity = {
            "case": case.record(),
            "envId": case.env_id,
            "taskId": case.task_id,
            "verifiedReset": dict(manifest_sha256=case.manifest_sha256, **changes),
        }
        with pytest.raises(ValueError):
            LegacyCase.from_recording(identity)


def test_no_invalid_benchmark_combinations():
    task = gym.list_tasks(COMPOSE, split="dev")[0]
    assert gym.list_instances("dual_franka", task=task) == list(range(5))
    for bad in ({"instance": 5}, {"split": "eval"}, {"control_mode": "velocity"}, {"max_episode_steps": 5}):
        with pytest.raises(ValueError):
            gym.resolve_case(COMPOSE, task=task, **bad)
    exploration = next(t for t in rows("robocasa365") if not t["horizon"])
    assert not gym.list_instances("robocasa365", task=exploration["id"])
    with pytest.raises(ValueError):
        gym.resolve_case("robocasa365/v1", task=exploration["id"])
    for bad in ({"layout_id": 1, "style_id": 2}, {"layout_id": 2}, {"seed": 10, "instance": 3}):
        with pytest.raises(ValueError):
            gym.resolve_case("robocasa365", task="OpenDrawer", **bad)


def test_dashboard_matches_portable_cases_and_batch_export():
    cards = profiles()
    assert len([x for x in cards if x["category"] == "benchmark"]) == 5
    for profile in cards:
        for task in profile["tasks"]:
            if task.get("runtime", {}).get("error"):
                continue
            item = resolve(profile["id"], task["id"], {})
            assert gym.Case.from_record(item.record()) == item
            assert not item.options.keys() & {"endpoint", "source_root", "config_root"}
    assert len(list(export("behavior_1k", "turning_on_radio", {"split": "train"}))) == 300
    benchmark = list(export("libero_pro", "libero_goal_task/0", {"instance": 17}))
    assert (
        len(benchmark) == 50
        and benchmark[17] == gym.resolve_case("libero_pro", task="libero_goal_task/0", instance=17).record()
    )
    custom = list(export("explore/libero_pro", "libero_goal_task/0", {"seed": 15}))
    assert len(custom) == 1 and custom[0]["protocol_id"] is None
    for opaque in ("endpoint", "archive_sha256", "task_id", "source_root"):
        with pytest.raises(ValueError):
            resolve("autolife", "mobile_push", {opaque: "from browser"})


def test_mobile_index_pins_real_bytes_and_rejects_partial_archive(tmp_path):
    path = tmp_path / "manifest.json"
    groups = {
        group: [{"task_group_id": f"{group}_fixture_{i}", "task_type": group} for i in range(20)]
        for group in ("same_room", "cross_room")
    }
    manifest = {"dataset_version": "v1", "task_groups": groups}
    path.write_text(json.dumps(manifest))
    catalog = from_manifest(path)
    assert len(catalog["instances"]) == 40
    assert catalog["sha256"] == sha256(path.read_bytes()).hexdigest()
    groups["cross_room"].pop()
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        from_manifest(path)


def test_offline_mobile_index_cli(tmp_path, monkeypatch):
    from alpha_gym.catalog.index_mobile import main, read_manifest
    from alpha_gym.catalog.mobile import mobile_archive

    path = tmp_path / "manifest.json"
    groups = {
        key: [{"task_group_id": f"{key}_layout_{n}", "task_type": key} for n in range(20)]
        for key in ("same_room", "cross_room")
    }
    path.write_text(json.dumps({"dataset_version": "v1", "task_groups": groups}))
    dest = tmp_path / "index.json"
    command = ["alpha-gym-index-mobile", str(path), "--output", str(dest)]
    monkeypatch.setattr(sys, "argv", [*command, "--sha256", "0" * 64])
    with pytest.raises(SystemExit):
        main()
    assert not dest.exists()
    monkeypatch.setattr(sys, "argv", command)
    main()
    with pytest.raises(SystemExit):
        main()
    with pytest.raises(ValueError):
        read_manifest("/file", "-bad")
    monkeypatch.delenv("ALPHA_GYM_MOBILE_PUSH_CONFIG", raising=False)
    monkeypatch.delenv("ALPHA_GYM_MOBILE_PUSH_INDEX", raising=False)
    profile = tmp_path / "profile.json"
    monkeypatch.setenv("ALPHA_GYM_MANAGED_PROFILE", str(profile))
    load = mobile_archive.__wrapped__
    assert load()["instances"]
    profile.write_text("[")
    assert load()["instances"]
    profile.write_text(json.dumps({"archive": json.loads(dest.read_text())}))
    assert len(load()["instances"]) == 40
    monkeypatch.setenv("ALPHA_GYM_MOBILE_PUSH_INDEX", str(dest))
    assert load()["sha256"] == sha256(path.read_bytes()).hexdigest()


def test_exploration_seed_change_updates_case_only_after_reset():
    class Simulator:
        def reset(self, seed):
            if seed == 8:
                raise ValueError("Reset failed")
            return {}, {"seed": seed}

    env = gym.Env(Simulator(), "dual_franka", "free_play")
    initial = gym.resolve_case("dual_franka", task="free_play", seed=3)
    env.case = initial
    env.reset(seed=7)
    assert env.case.seed == 7 and initial.seed == 3
    with pytest.raises(ValueError, match="Reset failed"):
        env.reset(seed=8)
    assert env.reset()[1]["seed"] == 7
    assert gym.Case.from_record(env.case.record()) == env.case


@pytest.mark.parametrize(
    "invalid",
    [
        {"seed": True},
        {"seed": -1},
        {"task_id": None},
        {"env_id": "not_an_environment"},
        {"unexpected": True},
        {"options": {"instance": 50}},
        {"options": {"seed": 3}},
        {"options": {"source_root": "/untrusted"}},
        {"options": {"instance": False}},
    ],
)
def test_legacy_case_readers_share_portable_validation(invalid):
    identity = LegacyCase("benchmark.libero_pro", "libero_goal_task/0", {"instance": 17}).record()
    for reader in (LegacyCase.from_record, gym.Case.from_record, gym.migrate_case):
        with pytest.raises(ValueError):
            reader({**identity, **invalid})
        with pytest.raises(ValueError):
            reader(identity, runtime_options={"instance": 8})


def test_case_iteration_scopes_keep_reporting_and_exploration_separate():
    task = "assembling_gift_baskets"
    assert [c.instance for c in gym.iter_cases("behavior_1k/2026", task=task)] == list(range(10))
    assert [c.instance for c in gym.iter_cases("behavior_1k", task=task)] == list(range(20))
    assert [c.instance for c in gym.iter_cases("behavior_1k", task=task, scope="selected")] == [10]
    dev = gym.iter_cases(COMPOSE, task_options={"split": "dev"}, scope="selected")
    assert [(c.task_id, c.instance) for c in dev] == [(t, 0) for t in gym.list_tasks(COMPOSE, split="dev")]
