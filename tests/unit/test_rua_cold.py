"""Cold copies must be byte-identical before any cache can be evicted."""

import json
import zlib
from hashlib import sha256
from zipfile import BadZipFile

import numpy as np
import pytest

from alpha_gym.data_engine.recording.frames import STORE, metadata, save_frame
from alpha_gym.data_engine.util import append, digest, write
from tools.rua.cold_frames import archive_path, process


@pytest.fixture()
def public(tmp_path):
    base = tmp_path / "search" / "branch" / "episodes" / "episode" / "00"
    pub = base / "public"
    journal = pub / "observations.jsonl"
    shapes = {}
    for i in range(37):
        ref = save_frame(pub, i, {"agent": dict(rgb=np.full((7, 11, 3), i, "u1"))}, shapes)
        append(journal, dict(frame=ref))
    write(pub / STORE / "agent/.zarray", metadata([7, 11, 3], 37))
    result = dict(steps=36, checksums={"public/observations.jsonl": sha256(journal.read_bytes()).hexdigest()})
    write(base / "result.json", dict(result, digest=digest(result)))
    return pub


def contents(path):
    return {f.relative_to(path): f.read_bytes() for f in path.rglob("*") if f.is_file()}


def test_cold_roundtrip_and_partial_last_group(public):
    original = contents(public)
    assert not process(public, "pack")["released"]
    assert contents(public) == original
    assert process(public, "pack", evict=True)["released"]
    assert not (public / STORE).exists()
    process(public, "check")
    process(public, "restore")
    assert contents(public) == original
    with pytest.raises(ValueError, match="overwrite"):
        process(public, "restore")


@pytest.mark.parametrize(
    "what", ["new_file", "chunk", "receipt", "broken_archive", "journal", "link", "loss"]
)
def test_eviction_rejects_changes_and_preserves_every_remaining_byte(public, what):
    process(public, "pack")
    store = public / STORE
    frame = store / "agent/30.0.0.0"
    if what == "new_file":
        (store / "notes").write_text("operator content")
    elif what == "chunk":
        frame.write_bytes(zlib.compress(bytes([255]) * 231, 1))
    elif what == "receipt":
        path = public.parent / "result.json"
        write(path, dict(json.loads(path.read_bytes()), steps=38))
    elif what == "broken_archive":
        archive_path(public).write_bytes(b"truncated")
    elif what == "journal":
        append(public / "observations.jsonl", dict(frame={}))
    elif what == "link":
        frame.unlink()
        frame.symlink_to(store / "agent/31.0.0.0")
    else:
        frame.unlink()
    original = contents(public)
    with pytest.raises((ValueError, BadZipFile, KeyError)):
        process(public, "pack", evict=True)
    assert contents(public) == original
