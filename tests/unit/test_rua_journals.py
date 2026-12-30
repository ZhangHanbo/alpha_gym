"""The raw, portable journal remains identical through native compression and failures."""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from alpha_gym.data_engine.recording import journals, sha


@pytest.fixture
def journal(tmp_path):
    path = tmp_path / "world.jsonl"
    path.write_bytes(b'{"step":1,"world":{"object":[1,2,3]}}\n' * 60000)
    return path


def test_hash_streams_and_compression_is_transparent(journal, monkeypatch):
    expected = hashlib.sha256(journal.read_bytes()).hexdigest()
    before = journal.stat()

    def no_full_read(*args):
        pytest.fail("journal hash must be streaming")

    monkeypatch.setattr(Path, "read_bytes", no_full_read)
    saved = journals.compact_world(journal.parent)
    assert saved >= 0 and sha(journal) == expected
    assert journals._attributes(journal.stat()) == journals._attributes(before)
    if sys.platform != "darwin":
        assert not saved
    assert list(journal.parent.iterdir()) == [journal]


@pytest.mark.parametrize(
    "event", ["no_space", "no_support", "timeout", "same_size", "metadata", "changed", "racing"]
)
def test_compaction_is_optional_and_never_overwrites_unknown_content(journal, monkeypatch, event):
    original = journal.read_bytes()
    before = journal.stat()
    monkeypatch.setattr(journals, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(journals, "_DITTO", sys.executable)
    monkeypatch.setattr(journals, "available", lambda f: 0 if event == "no_space" else 1 << 48)
    monkeypatch.setattr(os, "getuid", lambda: before.st_uid, raising=False)

    def substitute(args, **kwargs):
        assert event != "no_space"
        if event == "no_support":
            raise subprocess.CalledProcessError(1, args)
        if event == "timeout":
            raise subprocess.TimeoutExpired(args, 1)
        src, dst = map(Path, args[-2:])
        if event == "same_size":
            shutil.copy2(src, dst)
            return
        # Sparse placeholder for a lower-allocation filesystem copy.
        with dst.open("wb") as file:
            file.truncate(len(original))
        if event != "metadata":
            shutil.copystat(src, dst)
        else:
            dst.chmod(0o600 if before.st_mode & 0o077 else 0o640)
        if event == "racing":
            src.write_bytes(original + b"{}\n")

    monkeypatch.setattr(subprocess, "run", substitute)
    if event == "racing":
        monkeypatch.setattr(journals, "file_hash", lambda p: "matching")
    if event in ("changed", "racing"):
        with pytest.raises(ValueError, match="World journal"):
            journals.compact_world(journal.parent)
    else:
        assert journals.compact_world(journal.parent) == 0
    assert list(journal.parent.iterdir()) == [journal]
    assert journal.stat().st_ino == before.st_ino
    assert journal.read_bytes() == original + (b"{}\n" if event == "racing" else b"")
