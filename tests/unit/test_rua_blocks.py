"""Durability, cache isolation and Zarr interoperability on real encoded blocks."""

from __future__ import annotations

import shutil
import subprocess
import sys

import numpy as np
import pytest

from alpha_gym.data_engine.recording import blocks, pending
from alpha_gym.data_engine.recording.frames import BLOCK, STORE, frame_files, load_frame, metadata
from alpha_gym.data_engine.util import digest, rows, write


def _store(folder, n):
    rng = np.random.default_rng(11)
    cameras = {
        "head": rng.integers(256, size=(n, 9, 21, 3), dtype="u1"),
        "wrist": rng.integers(256, size=(n, 7, 11, 3), dtype="u1"),
    }
    shapes = {}
    writer = blocks.BlockJournal(folder, shapes)
    for step in range(n):
        payload = {name: {"rgb": a[step].copy()} for name, a in cameras.items()}
        writer.store(dict(step=step), payload)
        payload["head"]["rgb"].fill(123)
    return writer, cameras


@pytest.mark.parametrize("n", [1, BLOCK - 1, BLOCK, BLOCK + 1, 2 * BLOCK + 3])
def test_current_group_and_sealed_zarr_are_bit_exact(tmp_path, n):
    zarr = pytest.importorskip("zarr")
    folder = tmp_path / "public"
    writer, cameras = _store(folder, n)
    partial = list(blocks.prefix(folder))
    assert len(partial) == n
    for i, (base, obs) in enumerate(partial):
        assert obs["step"] == i
        for name, rgb in load_frame(base, obs["frame"]).items():
            np.testing.assert_array_equal(rgb, cameras[name][i])
    writer.flush()
    assert not (folder / blocks.PENDING).exists()
    observations = list(rows(folder / "observations.jsonl"))
    assert len(observations) == n
    for name, shape in writer.shapes.items():
        write(folder / STORE / name / ".zarray", metadata(shape, n, BLOCK))
    raw = zarr.open_group(str(folder / STORE), mode="r")
    for name, camera in cameras.items():
        assert raw[name].chunks == (BLOCK, *camera.shape[1:])
        np.testing.assert_array_equal(raw[name][:], camera)
    cache = {}
    for i in reversed(range(n)):
        frame = load_frame(folder, observations[i]["frame"], cache=cache)
        for name, image in frame.items():
            assert not image.flags.writeable
            assert image.base is None
            np.testing.assert_array_equal(image, cameras[name][i])


def test_kill_during_flush_does_not_duplicate_confirmed_rows(tmp_path):
    writer, _ = _store(tmp_path, BLOCK + 4)
    other = tmp_path / "spare"
    shutil.copytree(writer.spool, other)
    writer.flush()
    other.rename(writer.spool)
    # Simulate a torn write at the tail of the committed journal.
    path = tmp_path / "observations.jsonl"
    complete = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join(complete[:-2]) + complete[-2][:17])
    stream = list(blocks.prefix(tmp_path))
    assert [item["step"] for _, item in stream] == list(range(BLOCK + 4))
    assert stream[-1][0] == writer.spool and stream[-3][0] == tmp_path


def test_partial_or_damaged_chunks_never_reuse_a_prior_read(tmp_path):
    writer, _ = _store(tmp_path, BLOCK)
    writer.flush()
    ref = next(rows(tmp_path / "observations.jsonl"))["frame"]
    cache = {}
    load_frame(tmp_path, ref, cache=cache)
    name, chunk, _ = next(frame_files(ref))
    path = tmp_path / chunk
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Corrupt"):
        load_frame(tmp_path, ref, cache={})
    ref["cameras"][name]["block"] = 999
    ref["sha256"] = digest([0, ref["cameras"]])
    with pytest.raises(ValueError, match="descriptor"):
        load_frame(tmp_path, ref)


def test_out_of_order_tick_fails_closed(tmp_path):
    writer, _ = _store(tmp_path, 1)
    with pytest.raises(ValueError, match="Nonconsecutive"):
        writer.store(dict(step=2), {})
    assert len(list(blocks.prefix(tmp_path))) == 1


@pytest.mark.parametrize("fault", ["short", "oversized", "bytes", "shape", "sha", "link", "wrong_root"])
def test_pending_prefix_survives_damage_after_previous_observation(tmp_path, fault):
    writer, images = _store(tmp_path, BLOCK + 3)
    stream = list(blocks.prefix(tmp_path))
    folder, last = stream[-1]
    ref = last["frame"]
    path = writer.spool / pending.FILE
    assert sorted(entry.name for entry in writer.spool.iterdir()) == [pending.FILE, "observations.jsonl"]
    raw = path.read_bytes()
    offset = 0
    for _ in range(2):
        offset += 4 + int.from_bytes(raw[offset : offset + 4], "little")
    if fault == "short":
        path.write_bytes(raw[:-1])
    elif fault == "oversized":
        path.write_bytes(raw[:offset] + bytes([255]) * 4)
    elif fault == "bytes":
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    elif fault == "shape":
        ref["shapes"]["head"] = [8192, 8192, 3]
    elif fault == "sha":
        ref["sha256"] = "0" * 64
    elif fault == "link":
        target = path.rename(tmp_path / "outside")
        path.symlink_to(target)
    else:
        folder = tmp_path
    with pytest.raises(ValueError):
        load_frame(folder, ref)
    if fault != "link":
        base, previous = stream[-2]
        recovered = load_frame(base, previous["frame"])
        np.testing.assert_array_equal(recovered["head"], images["head"][-2])


def test_interrupted_process_recovers_exact_prefix_after_full_block(tmp_path):
    program = """
from pathlib import Path
import os, sys
import numpy as np
from alpha_gym.data_engine.recording import blocks
w = blocks.BlockJournal(Path(sys.argv[1]), {})
for step in range(blocks.BLOCK+5):
    # Alternating extreme intensities force modular wrap in both directions.
    image = np.full((5, 7, 3), (step % 2) * 255, np.uint8)
    w.store(dict(step=step), {"z": {"rgb": image}, "a": {"rgb": image[:, ::-1]}})
os._exit(42)
"""
    child = subprocess.run([sys.executable, "-c", program, str(tmp_path)], timeout=30)
    assert child.returncode == 42
    stream = list(blocks.prefix(tmp_path))
    assert len(stream) == BLOCK + 5
    for index, (base, row) in enumerate(stream):
        images = load_frame(base, row["frame"])
        assert set(images) == {"a", "z"}
        assert all(np.all(im == (index % 2) * 255) and not im.flags.writeable for im in images.values())


def test_cannot_extend_a_sealed_short_group_or_change_cameras(tmp_path):
    writer, _ = _store(tmp_path, 1)
    with pytest.raises(ValueError, match="geometry"):
        writer.store(dict(step=1), {"new": {"rgb": np.zeros((3, 4, 3), np.uint8)}})
    writer.flush()
    with pytest.raises(ValueError, match="partial final"):
        writer.store(dict(step=1), {})
