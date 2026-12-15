import json
import sys
from hashlib import sha256
from multiprocessing import Pipe
from pathlib import Path

import pytest

from alpha_gym import list_envs, list_tasks
from alpha_gym.benchmarks.franka_dual_pnp_compose.plans import build_task_definitions
from tools.replay_env_catalog import (
    AUTOLIFE,
    BEHAVIOR,
    CLASSIC_LIBERO,
    FLEXIV,
    FRANKA,
    LIBERO,
    ROBOCASA,
    EnvRuntime,
    _probe_runtime,
)
from tools.replay_sim import LiveError

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def runtime(monkeypatch):
    options = {"autolife_endpoint": "127.0.0.1:50051", "behavior_endpoint": "127.0.0.1:50052"}
    monkeypatch.delenv("ALPHA_GYM_MOBILE_PUSH_CONFIG", raising=False)
    monkeypatch.setattr(EnvRuntime, "_probe", fake_probe)
    return EnvRuntime(ROOT, **options)


def fake_probe(_runtime, kind, _candidates, *_options):
    if kind == "catalog":
        data = _probe_runtime("catalog", ())
    elif kind == "classic":
        data = {"libero_spatial/0": "Place the bowl"}
    elif kind == "libero":
        data = {"libero_goal_swap/0": "Open the drawer", "libero_10_task/9": "Move the bowl to the tray"}
    elif kind == "robocasa":
        data = {"OpenDrawer": "Open Drawer"}
    elif kind == "worker":
        data = {"cameras": ["topdown_rgb"], "instance": 0}
        if _options[-1] == AUTOLIFE:
            data.update(instance="frozen_case", archiveSha256="a" * 64)
    elif kind == "archive":
        data = {
            "instances": [{"id": "frozen_case", "label": "Frozen case", "group": "Same room"}],
            "sha256": "a" * 64,
        }
    else:
        data = True
    return sys.executable, data, None


def test_catalog_contains_all_registered_presets_and_cases(runtime):
    profiles = {profile["id"]: profile for profile in runtime.profiles()}
    assert list(profiles) == list_envs(legacy=True)
    assert all(profile["shared"] for profile in profiles.values())
    assert all(profile["runtime"]["error"] is None for profile in profiles.values())
    assert profiles[ROBOCASA]["tasks"][0]["label"] == "Open Drawer"
    assert profiles[AUTOLIFE]["runtime"]["state"] == "ready"
    for name in FRANKA, FLEXIV, AUTOLIFE, BEHAVIOR:
        assert [task["id"] for task in profiles[name]["tasks"]] == list_tasks(name)
    assert [task["group"] for task in profiles[LIBERO]["tasks"]] == ["Goal Swap", "Long Task"]
    assert profiles[LIBERO]["tasks"][0]["label"] == "Open the drawer"
    composition = next(task for task in profiles[FRANKA]["tasks"] if task["id"] == "composition")
    program_field, replica_field, _ = composition["fields"]
    assert [choice["id"] for choice in program_field["choices"]] == [
        task.task_id for task in build_task_definitions()
    ]
    assert replica_field["max"] == 49
    profiles[FRANKA]["tasks"].clear()
    assert runtime.profiles()[0]["tasks"]


def test_recheck_probes_workers_without_discarding_the_launch_configuration(runtime):
    assert runtime.profiles()[2]["runtime"]["workerCase"]["instance"] == "frozen_case"
    profiles = {profile["id"]: profile for profile in runtime.profiles(refresh=True)}
    assert profiles[AUTOLIFE]["runtime"]["state"] == "ready"
    assert profiles[AUTOLIFE]["runtime"]["workerCase"]["cameras"] == ["topdown_rgb"]
    assert profiles[FRANKA]["tasks"][0]["agent"]["when"]["value"] == "cartesian"


@pytest.mark.parametrize(
    "profile,task,options,expected,seed",
    [
        (
            FRANKA,
            "block_transfer",
            {"direction": "right_to_left"},
            {"direction": "right_to_left", "control_mode": "cartesian"},
            0,
        ),
        (
            FRANKA,
            "composition",
            {"replica_index": 49},
            {"task_id": "train_pair_00", "replica_index": 49, "control_mode": "position"},
            None,
        ),
        (FLEXIV, "t08", {}, {}, None),
        (AUTOLIFE, "free_play", {}, {"endpoint": "127.0.0.1:50051"}, None),
        (CLASSIC_LIBERO, "libero_spatial/0", {"instance": 5}, {"instance": 5}, 0),
        (LIBERO, "libero_goal_swap/0", {"instance": 5}, {"init_mode": "saved", "instance": 5}, None),
        (LIBERO, "libero_goal_swap/0", {"init_mode": "seeded", "seed": 12}, {"init_mode": "seeded"}, 12),
        (ROBOCASA, "OpenDrawer", {"split": "target", "seed": 7}, {"split": "target"}, 7),
        (
            BEHAVIOR,
            "turning_on_radio",
            {"instance": 19},
            {"split": "public_test", "instance": 19, "endpoint": "127.0.0.1:50052"},
            None,
        ),
    ],
)
def test_validate_passes_only_native_options(runtime, profile, task, options, expected, seed):
    assert runtime.validate(profile, task, options) == {
        "options": expected,
        "seed": seed,
        "archive_config": None,
    }


@pytest.mark.parametrize(
    "profile,task,options,match",
    [
        (FRANKA, "absent", {}, "Choose a task"),
        (FRANKA, "free_play", {"seed": True}, "integer"),
        (FRANKA, "composition", {"replica_index": 50}, "0 to 49"),
        (FRANKA, "composition", {"task_id": "absent"}, "listed value"),
        (AUTOLIFE, "free_play", {"endpoint": "127.0.0.1:2"}, "Unavailable environment options"),
        (AUTOLIFE, "mobile_push", {"instance_id": "case", "archive_sha256": "z" * 64}, "hexadecimal"),
        (LIBERO, "libero_goal_swap/0", {"init_mode": "seeded", "instance": 0}, "Unavailable"),
        (BEHAVIOR, "turning_on_radio", {"instance": 20}, "indices are 0 through 19"),
    ],
)
def test_validate_rejects_invalid_cases(runtime, profile, task, options, match):
    with pytest.raises(LiveError, match=match) as error:
        runtime.validate(profile, task, options)
    assert error.value.status == 400


def test_missing_optional_runtimes_do_not_hide_other_catalogs(runtime, monkeypatch):
    def only_remote(self, kind, candidates, *options):
        if kind in {"pybullet", "libero"}:
            return None, None, f"Missing {kind}"
        return fake_probe(self, kind, candidates, *options)

    monkeypatch.setattr(EnvRuntime, "_probe", only_remote)
    runtime.endpoints[AUTOLIFE] = None
    profiles = {profile["id"]: profile for profile in runtime.profiles()}
    assert profiles[FRANKA]["runtime"]["error"] == "Missing pybullet"
    assert profiles[FRANKA]["tasks"]
    assert profiles[LIBERO]["runtime"]["error"] == "Missing libero"
    assert profiles[AUTOLIFE]["runtime"]["error"].endswith("--autolife-endpoint.")
    assert profiles[BEHAVIOR]["runtime"]["error"] is None
    with pytest.raises(LiveError, match="Missing libero") as error:
        runtime.validate(LIBERO, "libero_goal_swap/0", {})
    assert error.value.status == 503


def test_mobile_push_binds_the_connected_layout_without_manual_input(runtime):
    profile = next(item for item in runtime.profiles() if item["id"] == AUTOLIFE)
    task = next(item for item in profile["tasks"] if item["id"] == "mobile_push")
    assert task["fields"] == []
    expected = {"instance_id": "frozen_case", "archive_sha256": "a" * 64}
    assert runtime.validate(AUTOLIFE, "mobile_push", {})["options"] == {
        **expected,
        "endpoint": "127.0.0.1:50051",
    }
    for stale in ({"instance_id": "other"}, {"archive_sha256": "0" * 64}):
        with pytest.raises(LiveError, match="Recheck") as error:
            runtime.validate(AUTOLIFE, "mobile_push", {**expected, **stale})
        assert error.value.status == 409


def test_worker_recheck_recovers_a_missing_tunnel_without_affecting_local_tasks(runtime):
    class Tunnel:
        reason = "SSH connection failed"

        def ensure(self):
            return self.reason

    runtime.autolife_tunnel = tunnel = Tunnel()
    profiles = {profile["id"]: profile for profile in runtime.profiles()}
    assert profiles[AUTOLIFE]["runtime"]["detail"] == tunnel.reason
    assert profiles[AUTOLIFE]["runtime"]["workerCase"] is None
    assert profiles[FRANKA]["runtime"]["state"] == "ready"
    tunnel.reason = None
    runtime.profiles(refresh=True)
    assert runtime.validate(AUTOLIFE, "mobile_push", {})["options"]["instance_id"] == "frozen_case"
    tunnel.reason = "SSH disconnected"
    with pytest.raises(LiveError, match="SSH disconnected") as error:
        runtime.validate(AUTOLIFE, "mobile_push", {})
    assert error.value.status == 503


def test_mobile_push_config_selects_verified_manifest_identity(runtime, tmp_path):
    config_file = tmp_path / "mobile-push.yaml"
    runtime.archive_config = str(config_file)
    case = runtime.validate(AUTOLIFE, "mobile_push", {"instance_id": "frozen_case"})
    assert case == {
        "options": {"instance_id": "frozen_case", "archive_sha256": "a" * 64, "endpoint": "127.0.0.1:50051"},
        "seed": None,
        "archive_config": str(config_file),
    }
    with pytest.raises(LiveError, match="listed value"):
        runtime.validate(AUTOLIFE, "mobile_push", {"instance_id": "unlisted_case"})


def test_mobile_push_probe_reads_cases_and_digest_from_manifest(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    manifest = {
        "dataset_version": "v1",
        "task_groups": {
            "same_room": [{"task_group_id": "same_instance", "task_type": "same_room"}],
            "cross_room": [{"task_group_id": "cross_instance", "task_type": "cross_room"}],
        },
        "task_group_counts": {"same_room": 1, "cross_room": 1},
    }
    contents = json.dumps(manifest).encode()
    (archive / "manifest.json").write_bytes(contents)
    (archive / "checksums.json").write_text('{"files": {}}')
    config = tmp_path / "mobile_push.yaml"
    config.write_text(
        "schema_version: 1\npaths:\n"
        "  archive_root: archive\n  behavior_deps_root: og\n  autolife_sim_root: sim\n"
    )

    result = _probe_runtime("archive", [str(config)])

    assert result["sha256"] == sha256(contents).hexdigest()
    assert [(entry["id"], entry["group"]) for entry in result["instances"]] == [
        ("same_instance", "Same room"),
        ("cross_instance", "Cross room"),
    ]


def test_launch_uses_the_selected_interpreter_and_exact_options(runtime):
    config = runtime.validate(LIBERO, "libero_10_task/9", {})
    host, child = Pipe()
    with host, child:
        process = runtime.launch(None, (child, LIBERO, "libero_10_task/9", config))
        assert process.command[:-1] == [
            sys.executable,
            "-m",
            "tools.worker",
            str(child.fileno()),
            LIBERO,
            "libero_10_task/9",
        ]
        assert json.loads(process.command[-1]) == config
        assert process.directory == ROOT


def test_failed_probe_blocks_launch_until_recheck(runtime, monkeypatch):
    def probe(self, kind, candidates, *options):
        if kind == "worker":
            return None, None, "Connection refused"
        return fake_probe(self, kind, candidates, *options)

    monkeypatch.setattr(EnvRuntime, "_probe", probe)
    profiles = {profile["id"]: profile for profile in runtime.profiles(refresh=True)}
    status = profiles[AUTOLIFE]["runtime"]
    assert status["state"] == "unavailable" and status["error"] and "Connection refused" in status["detail"]
    with pytest.raises(LiveError, match="recheck"):
        runtime.validate(AUTOLIFE, "free_play", {})
    monkeypatch.setattr(EnvRuntime, "_probe", fake_probe)
    runtime.profiles(refresh=True)
    assert runtime.validate(AUTOLIFE, "free_play", {})["options"]["endpoint"]


def test_remote_case_runtime_checks_configuration_without_claiming_a_connection(monkeypatch, tmp_path):
    probes = []

    def probe(self, kind, candidates, *options):
        probes.append(kind)
        return fake_probe(self, kind, candidates, *options)

    monkeypatch.setattr(EnvRuntime, "_probe", probe)
    profile = tmp_path / "managed.json"
    runtime = EnvRuntime(ROOT, managed_profile=str(profile), autolife_endpoint="", behavior_endpoint="")
    assert runtime.check_runtime("behavior_1k")["state"] == "unavailable"
    with pytest.raises(LiveError, match="managed-profile") as error:
        runtime.validate("autolife", "free_play", {})
    assert error.value.status == 503
    profile.write_text(json.dumps({"behavior": {"python": "simulator-python"}}))
    assert runtime.check_runtime("autolife")["state"] == "unavailable"
    assert runtime.check_runtime("behavior_1k")["state"] == "configured"
    assert runtime.check_runtime("dual_franka")["state"] == "ready"
    endpoint = EnvRuntime(ROOT, autolife_endpoint="127.0.0.1:55053")
    assert endpoint.check_runtime("autolife")["state"] == "configured"
    assert probes == ["remote", "pybullet", "remote"]
