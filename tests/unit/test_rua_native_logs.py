"""Worker diagnostics may arrive after the JSON result has been written."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

from alpha_gym.data_engine.rua import campaign


def test_even_late_native_stdout_goes_to_stderr():
    program = r"""
import atexit, ctypes, os, sys
from alpha_gym.data_engine.rua import cli
def late():
    os.write(1, b"late native warning\n")
def task(*a, **k):
    print("worker log")
    if os.name == "posix":
        ctypes.CDLL(None).puts(b"buffered native warning")
    atexit.register(late)
    return {"one": "document"}
cli._catalog = task
sys.argv = ["rua", "catalog"]
raise SystemExit(cli.entrypoint())
"""
    child = subprocess.run([sys.executable, "-c", program], capture_output=True, check=True)
    assert json.loads(child.stdout) == {"one": "document"}
    assert b"worker log" in child.stderr and b"late native warning" in child.stderr
    if os.name == "posix":
        assert b"buffered native warning" in child.stderr


def test_damaged_json_is_a_failed_job_and_the_log_survives(tmp_path, monkeypatch):
    job = campaign.Job("libero_classic/libero_goal/8")

    def run(*a, **kw):
        return SimpleNamespace(returncode=0, stdout=b'bad output\n{"metrics":{"paired_success":8}}')

    monkeypatch.setattr(campaign.subprocess, "run", run)
    entry = campaign._invoke("rua", tmp_path, 0, job, 0)
    assert entry["code"] == 2 and entry["error"] == "invalid_worker_json" and entry["worker_code"] == 0
    assert "metrics" not in entry
    with open(entry["log"], "rb") as handle:
        assert b"bad output" in handle.read()
