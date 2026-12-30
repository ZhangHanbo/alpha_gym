"""Examples of the raw replay link across a rollout upgrade."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from alpha_gym.data_engine.util import digest, file_hash, write
from tools.rua import launch, review_dashboard


@pytest.fixture
def installation(tmp_path):
    prefix = tmp_path / "stage with 'quoted' paths"
    (prefix / "site" / "alpha_gym").mkdir(parents=True)
    lib = prefix / "site" / "alpha_gym" / "__init__.py"
    lib.write_text("VERSION = 'archived'\n")
    (prefix / "dist").mkdir()
    wheel = prefix / "dist" / "example.whl"
    wheel.write_bytes(b"witness")
    shutil.copy(launch.__file__, prefix / "rua")
    config = dict(
        schema="alpha_gym.rua.deploy/v1",
        prefix=str(prefix),
        wheel=file_hash(wheel),
        files={str(f.relative_to(prefix)): file_hash(f) for f in (lib, prefix / "rua", wheel)},
        runtimes={"robocasa365": {"python": sys.executable, "sources": [str(prefix / "deps")]}},
    )
    write(prefix / "deployment.json", config)
    return prefix, config


def test_replay_interpreter_loads_the_recorded_release_and_preserves_arguments(
    tmp_path, installation, monkeypatch
):
    prefix, config = installation
    monkeypatch.setenv("TEST_LOCAL_CREDENTIAL", "not-for-the-wrapper")
    args = review_dashboard.interpreters(tmp_path, prefix, config)
    assert list(args) == ["robocasa_python"]
    exe = Path(args["robocasa_python"])
    assert "not-for-the-wrapper" not in exe.read_text()
    assert exe.stat().st_mode & 0o077 == 0
    data = "an argument with $(literal) spaces"
    command = [
        exe,
        "-c",
        "import json,sys,alpha_gym; print(json.dumps([alpha_gym.VERSION,sys.argv[1]]))",
        data,
    ]
    # The cwd contains the checkout. The recorded wheel must still take priority.
    result = subprocess.run(command, cwd=review_dashboard.REPO, capture_output=True, check=True)
    assert json.loads(result.stdout) == ["archived", data]

    (prefix / "site" / "alpha_gym" / "__init__.py").write_text("VERSION = 'replacement'")
    result = subprocess.run(command, cwd=review_dashboard.REPO, capture_output=True)
    assert result.returncode and b"Modified deployment file" in result.stderr
    assert not result.stdout


def test_module_replay_imports_the_archived_package_even_from_the_checkout(tmp_path, installation):
    prefix, config = installation
    module = prefix / "site/alpha_gym/probe.py"
    module.write_text("import sys, alpha_gym\nprint(alpha_gym.VERSION, sys.argv[1])\n")
    config["files"][str(module.relative_to(prefix))] = file_hash(module)
    write(prefix / "deployment.json", config)
    exe = review_dashboard.interpreters(tmp_path, prefix, config)["robocasa_python"]
    result = subprocess.run(
        [exe, "-m", "alpha_gym.probe", "two words"],
        cwd=review_dashboard.REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "archived two words"


def test_snapshot_and_simulator_must_be_from_same_release(tmp_path, installation):
    prefix, config = installation
    record = dict(schema="alpha_gym.rua.review/v1", wheel="other")
    write(tmp_path / "current.json", dict(**record, sha256=digest(record)))
    with pytest.raises(ValueError, match="same installed release"):
        review_dashboard.dashboard(tmp_path, prefix, 0, tmp_path)

    with pytest.raises(ValueError, match="Missing simulator runtime"):
        review_dashboard.run_interpreter(prefix, config["wheel"], "libero_classic", [])
    with pytest.raises(ValueError, match="Missing simulator runtime"):
        review_dashboard.run_interpreter(prefix, config["wheel"], "host", [])


def test_legacy_viewer_override_only_changes_affected_worker():
    worker = "alpha_gym/dashboard/data_replay_worker.py"
    config = {"files": {"site/" + worker: review_dashboard.LEGACY_WORLD_COMPARISON}}
    command = ["-m", "alpha_gym.dashboard.data_replay_worker", "45"]
    select = review_dashboard.worker_arguments
    assert select("robocasa365", config, command) == [str(review_dashboard.REPO / worker), "45"]
    assert select("libero_classic", config, command) == command
    assert select("robocasa365", config, ["-c", "pass"]) == ["-c", "pass"]
    config["files"]["site/" + worker] = "other"
    assert select("robocasa365", config, command) == command


def test_snapshot_manifest_is_verified_before_choosing_the_runtime(tmp_path, installation):
    prefix, config = installation
    write(tmp_path / "current.json", dict(schema="alpha_gym.rua.review/v1", wheel=config["wheel"], sha256=""))
    with pytest.raises(ValueError, match="Invalid review index"):
        review_dashboard.dashboard(tmp_path, prefix, 0, tmp_path)
