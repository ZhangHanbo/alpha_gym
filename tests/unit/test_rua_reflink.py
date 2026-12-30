"""A snapshot is never a substitute for admission or freshly projected bytes."""

import errno
import os
import shutil
import sys

import pytest

from alpha_gym.data_engine.rua import reflink
from alpha_gym.data_engine.rua.archive import pack

from .test_rua_training import tiny_episode


def _copy(src, dst):
    shutil.copyfile(src, dst)
    return True


@pytest.mark.parametrize("cap", [1, 16 * 1024**2])
@pytest.mark.parametrize("corrupt", ["none", "tail", "same_size"])
def test_only_byte_identical_hints_can_back_a_new_episode(tmp_path, monkeypatch, cap, corrupt):
    public = tmp_path / "public"
    profile = tiny_episode(public)
    hint = tmp_path / "hint.rua"
    expected = pack(public, hint, profile)
    raw = hint.read_bytes()
    if corrupt == "tail":
        hint.write_bytes(raw + b"privileged")
    elif corrupt == "same_size":
        hint.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    # Exercise both branches even on filesystems without copy-on-write.
    monkeypatch.setattr(reflink, "_clone", _copy)
    monkeypatch.setattr(reflink, "_BUFFER", cap)
    destination = tmp_path / "episode.rua"
    assert pack(public, destination, profile, snapshot=hint) == expected
    assert destination.read_bytes() == raw and not destination.samefile(hint)
    hint.write_bytes(b"changed")
    assert destination.read_bytes() == raw
    assert not list(tmp_path.glob(".packing-*"))


def test_failed_encoder_and_racing_publish_leave_no_partial(tmp_path, monkeypatch):
    hint = tmp_path / "source"
    hint.write_bytes(b"bytes")
    dest = tmp_path / "target"
    monkeypatch.setattr(reflink, "_clone", _copy)
    with pytest.raises(RuntimeError):
        with reflink.episode_file(dest, hint) as output:
            output.write(b"partial")
            raise RuntimeError("writer interrupted")
    assert not dest.exists()
    with pytest.raises(FileExistsError):
        with reflink.episode_file(dest, hint) as output:
            output.write(b"bytes")
            dest.write_bytes(b"another writer")
    assert dest.read_bytes() == b"another writer" and hint.read_bytes() == b"bytes"
    assert not list(tmp_path.glob(".packing-*"))


def test_low_space_on_stale_hint_stops_publish(tmp_path, monkeypatch):
    hint = tmp_path / "source"
    hint.write_bytes(b"bytes")
    dest = tmp_path / "target"

    def full(*args):
        raise OSError(errno.ENOSPC, "no capacity")

    monkeypatch.setattr(reflink, "_clone", _copy)
    monkeypatch.setattr(reflink, "check_space", full)
    with pytest.raises(OSError) as exc:
        with reflink.episode_file(dest, hint) as output:
            output.write(b"payload")
    assert exc.value.errno == errno.ENOSPC and not dest.exists()
    assert not list(tmp_path.glob(".packing-*"))


def test_native_clone_independent_or_fresh_fallback(tmp_path):
    src = tmp_path / "snapshot"
    payload = os.urandom(8192)
    src.write_bytes(payload)
    link = tmp_path / "link"
    link.symlink_to(src)
    assert not reflink._clone(link, tmp_path / "indirect")
    dest = tmp_path / "target"
    with reflink.episode_file(dest, src) as stream:
        stream.write(payload)
    assert not src.samefile(dest)
    assert dest.stat().st_nlink == 1
    if sys.platform != "win32":
        assert dest.stat().st_mode & 0o777 == 0o600
    dest.write_bytes(b"different")
    assert src.read_bytes() == payload
