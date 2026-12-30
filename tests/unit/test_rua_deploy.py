"""Integrity checks for shared wheels and isolated simulator dependencies."""

import json
from types import SimpleNamespace

import pytest

from alpha_gym.data_engine.rua import doctor
from tools.rua import deploy


def test_lock_matches_only_the_active_venv(monkeypatch, tmp_path):
    lock = tmp_path / "packages.txt"
    lock.write_text("test-lib==1.2.3\n")
    fake = SimpleNamespace(metadata={"Name": "Test_Lib"}, version="1.2.3")
    monkeypatch.setattr(doctor, "distributions", lambda path: [fake])
    assert doctor.verify_dependencies(lock) == 1
    for invalid in ("", "test-lib==1.2\n", "test-lib==1.2.3\nextra==1\n"):
        lock.write_text(invalid)
        with pytest.raises(ValueError, match="differ"):
            doctor.verify_dependencies(lock)


def test_reuse_validates_release_and_solver_set_without_installation(monkeypatch, tmp_path):
    home = tmp_path / "venvs/host"
    home.mkdir(parents=True)
    lock = home / "packages.txt"
    lock.write_bytes(b"some-lib==3.0\n")
    interpreter = home / "python"
    interpreter.touch()
    record = dict(
        schema="alpha_gym.rua.deploy/v1",
        prefix=str(tmp_path),
        runtimes={"host": dict(python="venvs/host/python")},
        files={"venvs/host/packages.txt": deploy.checksum(lock)},
    )
    (tmp_path / "deployment.json").write_text(json.dumps(record))
    output = {"freeze": lock.read_bytes(), "compile": lock.read_bytes()}

    def fake(*args, **kwargs):
        assert args[:2] == ("uv", "pip") and args[2] in ("compile", "freeze")
        assert interpreter in args
        return SimpleNamespace(stdout=output[args[2]])

    monkeypatch.setattr(deploy, "run", fake)
    assert deploy._reuse(tmp_path, "host", ["some-lib"]) == (interpreter, lock.read_bytes())
    output["compile"] += b"other==1\n"
    with pytest.raises(ValueError, match="dependencies changed"):
        deploy._reuse(tmp_path, "host", ["other"])
    lock.write_text("other==1\n")
    with pytest.raises(ValueError, match="dependency lock"):
        deploy._reuse(tmp_path, "host", ["other"])
    with pytest.raises(ValueError, match="No missing"):
        deploy._reuse(tmp_path, "missing", [])


@pytest.mark.parametrize(
    "result,ready",
    [
        (dict(simulator_started=False, available_gpu_mib=11000, minimum_gpu_mib=10000), True),
        (dict(simulator_started=True, available_gpu_mib=11000, minimum_gpu_mib=10000), False),
        (dict(simulator_started=False, available_gpu_mib=9999, minimum_gpu_mib=10000), False),
        ({}, False),
        (RuntimeError("Missing operator acknowledgement"), False),
    ],
)
def test_managed_admission_is_fail_closed_and_read_only(monkeypatch, result, ready):
    from alpha_gym.remote import managed

    seen = []

    class Client:
        def __init__(self, path, checkout, *, tunnel_factory):
            assert tunnel_factory is None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            seen.append("close")

        def probe_behavior(self):
            seen.append("probe")
            if isinstance(result, Exception):
                raise result
            return result

    monkeypatch.setattr(managed, "ManagedWorkers", Client)
    receipt = doctor.behavior_admission("managed.json")
    assert receipt["ready"] is ready
    assert seen == ["probe", "close"]
    if ready:
        assert receipt["simulator_started"] is False
        assert receipt["available_gpu_mib"] == 11000
    else:
        assert receipt["reason"] and receipt["error_type"]


def test_managed_failure_reports_local_health_and_returns_nonzero(monkeypatch, capsys, tmp_path):
    from tools.rua import launch

    monkeypatch.setattr(launch, "ROOT", tmp_path)
    monkeypatch.setattr(launch, "environment", lambda name, record: {})
    monkeypatch.setattr(launch, "command", lambda name, record: ["python", "-m", "entry"])

    def run(cmd, **kwargs):
        details = dict(package=str(tmp_path / "site/alpha_gym"))
        if "host" in cmd:
            details["behavior_admission"] = dict(ready=False, reason="missing operator acknowledgement")
        else:
            details["protected_states"] = 14500
        return SimpleNamespace(stdout=json.dumps(details))

    monkeypatch.setattr(launch.subprocess, "run", run)
    config = dict(files={}, wheel="d", runtimes={"host": {}, "libero_classic": {}})
    with pytest.raises(SystemExit) as exit_code:
        launch.doctor(config, tmp_path / "profile")
    assert exit_code.value.code == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["ready"]
    assert report["runtimes"]["libero_classic"]["protected_states"] == 14500
    assert not report["runtimes"]["host"]["behavior_admission"]["ready"]
    launch.doctor(config)
    assert json.loads(capsys.readouterr().out)["ready"]


@pytest.mark.parametrize("command", ["campaign", "collect"])
def test_installed_coordinators_inherit_their_absolute_launcher(tmp_path, monkeypatch, command):
    from tools.rua import launch

    config = dict(schema="alpha_gym.rua.deploy/v1", prefix=str(tmp_path), runtimes={"host": {}})
    (tmp_path / "deployment.json").write_text(json.dumps(config))
    seen = {}
    monkeypatch.setattr(launch, "ROOT", tmp_path)
    monkeypatch.setattr(launch.sys, "argv", ["rua", command, "input.json"])
    monkeypatch.setattr(launch, "environment", lambda name, record: {})
    monkeypatch.setattr(launch, "command", lambda name, record: ["python"])
    monkeypatch.setattr(launch.os, "execve", lambda path, argv, env: seen.update(env))
    launch.main()
    assert seen["ALPHA_GYM_RUA_LAUNCHER"] == str(tmp_path / "rua")


@pytest.mark.parametrize("name", ["index.html", "data_engine.js", "styles/data_engine.css", "data_files.js"])
def test_deployment_has_the_same_dashboard_as_the_checkout(tmp_path, name):
    source, installed = tmp_path / "web", tmp_path / "site" / "web"
    with pytest.raises(ValueError, match="dashboard"):
        deploy.verify_dashboard(source, installed)
    for root in (source, installed):
        (root / "styles").mkdir(parents=True)
        for file in ("index.html", "data_engine.js", "styles/data_engine.css", "data_files.js"):
            (root / file).write_text(file)
    deploy.verify_dashboard(source, installed)
    (installed / name).write_text("different")
    with pytest.raises(ValueError, match="dashboard"):
        deploy.verify_dashboard(source, installed)
    (installed / name).unlink()
    with pytest.raises(ValueError, match="dashboard"):
        deploy.verify_dashboard(source, installed)
