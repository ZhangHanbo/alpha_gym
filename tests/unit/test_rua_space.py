"""Space pressure must not become a failed policy outcome, even inside one job."""

import errno
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.core.contracts import ActionSpec
from alpha_gym.data_engine.recording import space
from alpha_gym.data_engine.recording.trace import TraceRecorder
from alpha_gym.data_engine.rua import slots
from alpha_gym.data_engine.rua.cli import main


def test_budget_scoped_to_worker_tree(tmp_path, monkeypatch):
    monkeypatch.delenv(space._ENV, raising=False)
    monkeypatch.setattr(space.shutil, "disk_usage", lambda _: SimpleNamespace(free=8 * space.GIB))
    with space.collection_budget(tmp_path / "uncreated", 6):
        assert space.floor_bytes() == 6 * space.GIB
        with space.collection_budget(tmp_path, 1):
            assert space.floor_bytes() == space.GIB
        command = [sys.executable, "-c", "import os; print(os.environ[" + repr(space._ENV) + "])"]
        assert subprocess.check_output(command).strip() == b"6"
    assert space._ENV not in os.environ and not (tmp_path / "uncreated").exists()


@pytest.mark.parametrize(
    "command",
    [
        ["prepare", "libero_classic/libero_goal/0", "--root"],
        ["run", "libero_classic/libero_goal/0", "--root"],
        ["export", "missing", "--output"],
        ["assemble", "missing", "--output"],
        ["rigo", "missing", "--output"],
    ],
)
def test_low_disk_prevents_allocating_runtime_or_export(tmp_path, monkeypatch, command):
    target = tmp_path / "absent" / "new"
    monkeypatch.setattr(space.shutil, "disk_usage", lambda _: SimpleNamespace(free=space.GIB))
    assert main([*command, str(target), "--reserve-gib", "3"]) == space.CAPACITY_EXIT
    assert not target.parent.exists()


def test_capacity_stops_before_next_dispatch_and_releases_no_partial_receipt(tmp_path, monkeypatch):
    available = SimpleNamespace(free=6 * space.GIB)
    monkeypatch.setattr(space.shutil, "disk_usage", lambda _: available)
    with space.collection_budget(tmp_path, 4):
        recorder = TraceRecorder(tmp_path, "benchmark_rgb", ActionSpec("osc", (7,), "float64", "world"))
        recorder.stack.append("move")
        available.free = 3 * space.GIB
        with pytest.raises(OSError, match="disk reserve") as exc:
            recorder.command("move", np.zeros(7))
        assert exc.value.errno == errno.ENOSPC
        assert not (recorder.private / "dispatch.jsonl").exists()
        recorder.close()


@pytest.mark.parametrize("name", ["rollout-0", "expert-0"])
def test_partial_retained_and_same_attempt_reusable_at_zero_retries(tmp_path, name):
    destination = tmp_path / name
    with pytest.raises(OSError) as exc:
        with slots._acquiring(destination):
            destination.mkdir()
            (destination / "partial").write_text("bytes already committed")
            raise OSError(errno.ENOSPC, "test")
    assert exc.value.errno == errno.ENOSPC
    assert not destination.exists()
    (saved,) = tmp_path.glob(".capacity-*")
    assert (saved / "partial").read_text() == "bytes already committed"
    with slots._acquiring(destination):
        destination.mkdir()
    assert destination.exists()


def test_other_errors_keep_their_failure_evidence_in_place(tmp_path):
    dest = tmp_path / "rollout-0"
    with pytest.raises(OSError) as exc:
        with slots._acquiring(dest):
            dest.mkdir()
            raise OSError(errno.EIO, "I/O failure")
    assert exc.value.errno == errno.EIO and dest.exists()
