"""Real server subprocesses, each with its own ephemeral loopback TCP port."""

import json
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest


@pytest.fixture
def server_factory(tmp_path):
    counter = 0

    @contextmanager
    def start(task="object_centric.causal_dual_franka_v1", horizon=50, fault=False, control_mode="cartesian"):
        nonlocal counter
        counter += 1
        folder = tmp_path / str(counter)
        folder.mkdir()
        ready = folder / "ready.json"
        command = [sys.executable]
        if fault:
            command += [str(Path(__file__).with_name("fault_server.py"))]
        else:
            command += ["-m", "alpha_gym.remote.pybullet_server"]
        if not fault:
            command += ["--control-mode", control_mode]
        command += ["--task", task, "--horizon", str(horizon), "--port", "0", "--ready-file", str(ready)]
        with (folder / "server.log").open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 60
                while not ready.exists():
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise AssertionError((folder / "server.log").read_text())
                    time.sleep(0.05)
                yield json.loads(ready.read_text()), process, folder
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=10)

    return start
