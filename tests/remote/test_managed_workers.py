"""Managed lifecycle without SSH credentials, Isaac or a physical GPU."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

pytest.importorskip("grpc")

from alpha_gym.remote import managed, managed_host
from alpha_gym.remote.managed import AUTOLIFE, BEHAVIOR, ManagedWorkers
from alpha_gym.simulations.isaac import behavior_challenge as behavior

LAYOUT = "room_1"
HASH = "1" * 64


@pytest.fixture
def profile(tmp_path):
    data = {
        "host": "lab-5090",
        "owner": "0" * 32,
        "root": str(tmp_path / "host"),
        "archive": {"instances": [LAYOUT, "room_2"], "sha256": HASH},
        "autolife": {"python": "D:/venv/Scripts/python.exe", "config": "D:/config.yaml"},
        "behavior": {"python": "D:/env/python.exe", "source": "D:/upstream", "data": "D:/b"},
    }
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(data))
    return path


def test_cases_offline_and_input_binding(profile, tmp_path):
    manager = ManagedWorkers(profile, tmp_path, tunnel_factory=None)
    assert manager.status() == {"state": "idle"}
    assert manager.supports(AUTOLIFE) and manager.supports(BEHAVIOR)
    assert not manager.supports("playground.franka")
    assert manager._case(AUTOLIFE, "free_play", {}) == {
        "kind": "autolife",
        "instance_id": LAYOUT,
        "archive_sha256": HASH,
    }
    with pytest.raises(ValueError, match="archive"):
        manager.ensure(AUTOLIFE, "mobile_push", dict(instance_id=LAYOUT, archive_sha256="2" * 64))
    with pytest.raises(ValueError, match="layout"):
        manager.ensure(AUTOLIFE, "mobile_push", dict(instance_id="absent", archive_sha256=HASH))
    with pytest.raises(ValueError, match="public_test"):
        manager.ensure(BEHAVIOR, "bringing_water", dict(split="public_test", instance=20))
    with pytest.raises(RuntimeError, match="cancelled"):
        manager.ensure(BEHAVIOR, "bringing_water", dict(split="train", instance=0), cancelled=lambda: True)
    assert not (tmp_path / "host").exists()


def test_wsl_helper_can_differ_from_windows_worker_python(profile, tmp_path, monkeypatch):
    settings = json.loads(profile.read_text())
    settings["host_python"] = "C:/tools/python.exe"
    profile.write_text(json.dumps(settings))
    manager = ManagedWorkers(profile, tmp_path, tunnel_factory=None)

    def acquire(python, request, *_):
        assert python == "/mnt/c/tools/python.exe"
        assert request["runtime"] == settings["autolife"]
        raise RuntimeError("Busy. GPU occupied.")

    monkeypatch.setattr(manager, "_acquire", acquire)
    with pytest.raises(RuntimeError, match="GPU occupied"):
        manager.ensure(AUTOLIFE, "free_play", {})
    manager.profile["host_python"] = "C:/../bad.exe"
    with pytest.raises(ValueError, match="Windows Python"):
        manager.ensure(AUTOLIFE, "free_play", {})


def test_only_checked_packages_are_published(tmp_path):
    pkg = tmp_path / "alpha_gym"
    pkg.mkdir()
    source = pkg / "sample.py"
    source.write_text("x = 1")
    contents = managed._package(tmp_path)
    digest = hashlib.sha256(contents).hexdigest()
    destination = managed_host._install(tmp_path, digest, contents)
    assert managed_host._release(tmp_path, digest) == destination
    source.write_text("x = 2")
    assert managed._package(tmp_path) != contents
    assert (destination / "alpha_gym" / "sample.py").read_text() == "x = 1"
    with pytest.raises(ValueError, match="upload"):
        managed_host._install(tmp_path, "3" * 64, contents)
    (destination / "alpha_gym" / "sample.py").write_text("x = 3")
    with pytest.raises(RuntimeError, match="modified"):
        managed_host._release(tmp_path, digest)


def test_unlicensed_launch_and_probe_leave_host_untouched(tmp_path, monkeypatch):
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    root = tmp_path / "host"
    for operation in ("probe_behavior", "start"):
        with pytest.raises(RuntimeError, match="OMNI_KIT_ACCEPT_EULA"):
            managed_host._serve(dict(root=str(root), operation=operation))
        assert not root.exists()


def test_read_only_admission_before_worker_lock(tmp_path, monkeypatch, profile):
    config = json.loads(profile.read_text())
    python = tmp_path / "python.exe"
    python.touch()
    (tmp_path / "OmniGibson").mkdir()
    runtime = dict(python=str(python), source=str(tmp_path), data=str(tmp_path))
    responses = []
    monkeypatch.setattr(managed_host, "_send", lambda **fields: responses.append(fields))
    monkeypatch.setattr(managed_host, "_resources", lambda path, minimum: minimum + 128)
    monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "YES")
    managed_host._serve(
        dict(operation="probe_behavior", root=config["root"], runtime=runtime, min_gpu_mib=10000)
    )
    assert responses == [
        {"ready": dict(available_gpu_mib=10128, minimum_gpu_mib=10000, simulator_started=False)}
    ]
    assert not Path(config["root"]).exists()


def test_probe_never_builds_release_or_sends_credentials(profile, tmp_path, monkeypatch):
    client = ManagedWorkers(profile, tmp_path, tunnel_factory=None)

    def probe(python, request, archive, notify, cancelled):
        assert not archive and set(request) == {"operation", "root", "runtime", "min_gpu_mib"}
        assert request["operation"] == "probe_behavior"
        raise RuntimeError("Unlicensed")

    monkeypatch.setattr(client, "_acquire", probe)
    monkeypatch.setattr(managed, "_package", lambda *_: pytest.fail("Unexpected upload"))
    with pytest.raises(RuntimeError, match="Unlicensed"):
        client.probe_behavior()
    assert client.status() == {"state": "idle"}


def test_host_never_retires_foreign_or_active_worker(tmp_path):
    run = tmp_path / "own"
    run.mkdir()
    identity = {"owner": "a", "release": "123"}
    record = {"launch": run.name, "pid": os.getpid(), "identity": identity}
    managed_host._publish(tmp_path / "worker.json", record)
    for busy, owner in [(True, "a"), (False, "b")]:
        managed_host._publish(run / "status.json", {**record, "busy": busy, "faulted": False})
        with pytest.raises(RuntimeError, match="Busy"):
            managed_host._existing(tmp_path, {"owner": owner, "release": "456"}, Event())
        assert not (run / "retire").exists()
    assert managed_host._existing(tmp_path, identity, Event())["reused"]


def test_ssh_acquisition_and_reuse_under_exclusive_lock(tmp_path, profile, monkeypatch):
    """Run the real upload/bootstrap and lock protocol with local child processes in place of ssh."""
    # The simulated licensed host below contains only example.py and a mock worker record.
    monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "YES")
    shell = tmp_path / "ssh"
    shell.write_text('#!/bin/sh\nfor arg in "$@"; do last="$arg"; done\nexec /bin/sh -c "$last"\n')
    shell.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setattr(managed, "_windows_executable", lambda _: sys.executable)
    package = tmp_path / "alpha_gym"
    package.mkdir()
    (package / "example.py").write_text("x=1")
    settings = json.loads(profile.read_text())
    root = Path(settings["root"])
    run = root / "own"
    run.mkdir(parents=True)
    case = dict(kind="autolife", instance_id=LAYOUT, archive_sha256=HASH)
    identity = {
        "owner": settings["owner"],
        "release": hashlib.sha256(managed._package(tmp_path)).hexdigest(),
        "case": case,
        "runtime": hashlib.sha256(json.dumps(settings["autolife"], sort_keys=True).encode()).hexdigest(),
    }
    record = {"launch": "own", "pid": os.getpid(), "identity": identity}
    managed_host._publish(root / "worker.json", record)
    managed_host._publish(
        run / "status.json", {**record, "port": 50051, "boot": "test", "busy": False, "faulted": False}
    )
    closed = []

    class Tunnel:
        def __init__(self, host, port, remote_port):
            assert host == "lab-5090" and remote_port == 50051

        def ensure(self):
            return None

        def close(self):
            closed.append("forward")

    class Probe:
        def __init__(self, endpoint, timeout):
            self.boot_id = "test"
            self.channel = SimpleNamespace(close=lambda: closed.append("probe"))
            self.descriptor = {
                "managed": identity,
                "episode_busy": False,
                "episode_lease_seconds": 60,
                "capabilities": {"close_releases_episode": True},
                "scene": "mobile.mobile_push_v1",
                "instance_id": LAYOUT,
                "archive_sha256": HASH,
                "cameras": {"topdown_rgb": {}},
                "action": {"dim": 72, "frame": "joint", "contract": "autolife_joint_position_velocity_v1"},
            }

    monkeypatch.setattr(managed, "Client", Probe)
    progress: list[str] = []
    for attempt in range(2):
        with ManagedWorkers(profile, tmp_path, tunnel_factory=Tunnel) as manager:
            endpoint = manager.ensure(AUTOLIFE, "free_play", {}, progress=progress.append)
            assert endpoint.startswith("127.0.0.1:")
            assert manager.status()["reused"]
            assert "first frame" in progress[-1]
            with ManagedWorkers(profile, tmp_path, tunnel_factory=Tunnel) as contender:
                with pytest.raises(RuntimeError, match="Busy"):
                    contender.ensure(AUTOLIFE, "mobile_push", dict(instance_id=LAYOUT, archive_sha256=HASH))
        assert closed == ["probe", "forward"] * (attempt + 1)
    assert sum("Installing" in line for line in progress) == 1


@pytest.mark.parametrize("field", ["revision", "instance", "action", "managed", "episode_busy"])
def test_mismatched_worker_is_rejected_before_reset(field):
    case = {"task": "bringing_water", "instance": 0, "split": "train", "kind": "behavior"}
    ready = {"boot": "test", "identity": {"owner": "a", "release": "1"}}
    descriptor = {
        **case,
        "action": {"dim": 23, "frame": "joint", "contract": behavior.ACTION_CONTRACT},
        "scene": behavior.SCENE,
        "revision": behavior.REVISION,
        "version": behavior.VERSION,
        "observation_cameras": behavior.CAMERAS,
        "managed": ready["identity"],
        "capabilities": {"close_releases_episode": True},
        "episode_lease_seconds": 60,
        "episode_busy": False,
    }
    client = SimpleNamespace(boot_id="test", descriptor=descriptor)
    managed._check_worker(client, case, ready)
    descriptor[field] = {} if field == "action" else "different"
    with pytest.raises(RuntimeError):
        managed._check_worker(client, case, ready)


def test_cancel_during_startup_releases_ssh_and_retry_works(tmp_path, profile, monkeypatch):
    shell = tmp_path / "ssh"
    shell.write_text(
        '#!/bin/sh\nread script\nread settings\necho \'{"message":"waiting for host"}\'\nread until_closed\n'
    )
    shell.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    manager = ManagedWorkers(profile, tmp_path, tunnel_factory=None)
    for _ in range(2):
        progress: list[str] = []
        with pytest.raises(RuntimeError, match="cancelled"):
            manager.ensure(
                BEHAVIOR,
                "bringing_water",
                dict(split="train", instance=0),
                progress=progress.append,
                cancelled=lambda: "waiting for host" in progress,
            )
        assert manager.process is None and manager.status() == {"state": "idle"}
