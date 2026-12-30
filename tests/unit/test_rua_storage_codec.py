"""Storage compatibility across acquisition, export and training."""

import gzip
import json
from zipfile import ZipFile

import numpy as np
import pytest

from alpha_gym.data_engine.recording.compression import codec
from alpha_gym.data_engine.recording.frames import BLOCK, STORE, load_frame, metadata
from alpha_gym.data_engine.rua.archive import Episode, pack
from alpha_gym.data_engine.util import digest, encode

from .test_rua_training import tiny_episode


def test_storage_preflight_checks_the_installed_codecs(monkeypatch):
    from PIL import features

    from alpha_gym.data_engine.rua.doctor import check_storage

    assert check_storage()["rgb"] == "alpha_gym.rgb.v1"
    monkeypatch.setattr(features, "check", lambda key: False)
    with pytest.raises(RuntimeError, match="WebP"):
        check_storage()


def test_reject_even_empty_or_skippable_trailing_frames():
    from alpha_gym.data_engine.recording.compression import decode

    data = np.arange(1_000_000, dtype=np.uint8)
    packed = codec().encode(data)
    output = np.empty_like(data)
    decode(packed, output)
    np.testing.assert_array_equal(output, data)
    for extra in (codec().encode(b""), bytes.fromhex("502a4d1803000000") + b"abc"):
        with pytest.raises(ValueError):
            decode(packed + extra, output)


@pytest.mark.parametrize("dtype", ["i1", "u1", "<u2", ">i2", "<i8", ">u4"])
def test_integer_sensor_codes_are_lossless_but_not_metric_training_depth(tmp_path, dtype):
    from alpha_gym.data_engine.recording.depth import read_boundary, save_depth
    from alpha_gym.data_engine.rua.archive import _depth

    codes = np.arange(64, dtype=dtype).reshape(8, 8)[:, ::-1]
    codes[1, 0] = np.iinfo(dtype).max
    codes[1, 1] = np.iinfo(dtype).min
    ref = save_depth(tmp_path, 4, {"head": dict(depth=codes, intrinsics=np.eye(3), extrinsics=np.eye(4))})
    streams = {"head": (8, 8, 3)}
    data, block = read_boundary(tmp_path, ref, 4, streams=streams)
    assert data["head/depth"].dtype == codes.dtype and data["head/depth"].tobytes() == codes.tobytes()
    with pytest.raises(ValueError, match="representation"):
        _depth(block, streams, "libero_classic", legacy=False)


def test_archive_reads_previous_rgb_delta_schema(tmp_path):
    public = tmp_path / "public"
    current, old = tmp_path / "current.rua", tmp_path / "v2.rua"
    pack(public, current, tiny_episode(public))
    with Episode(current) as episode, ZipFile(current) as src, ZipFile(old, "w") as dst:
        data = json.loads(src.read("trajectory.json"))
        assert data["schema"] == "alpha_gym.rua/v3"
        data["schema"] = "alpha_gym.rua/v2"
        for name in src.namelist():
            if name.startswith("frames/"):
                _, start, camera = name.split("/")
                ticks = range(int(start), min(int(start) + data["block"], len(episode) + 1))
                a = np.stack([episode.observation(t)["cameras"][camera]["rgb"] for t in ticks])
                a[1:] = a[1:] - a[:-1]
                dst.writestr(name, codec().encode(a))
            elif name == "trajectory.json":
                dst.writestr(name, encode(data))
            else:
                dst.writestr(name, src.read(name))
    upgraded = tmp_path / "upgraded.rua"
    with Episode(current) as a, Episode(old) as b:
        assert not a.upgrade(upgraded)
        assert b.upgrade(upgraded)
        with Episode(upgraded) as c:
            assert c.verify() == a.verify()
            for k in reversed(range(len(a) + 1)):
                assert digest(a.observation(k)) == digest(b.observation(k)) == digest(c.observation(k))
    assert upgraded.read_bytes() == current.read_bytes()


def test_previous_zstd_group_stays_readable(tmp_path):
    from alpha_gym.data_engine.util import file_hash

    images = np.arange(BLOCK * 2 * 3 * 3, dtype=np.uint8).reshape(BLOCK, 2, 3, 3)
    path = tmp_path / STORE / "head/0.0.0.0"
    path.parent.mkdir(parents=True)
    path.write_bytes(codec().encode(images))
    refs = dict(head=dict(block=BLOCK, shape=[2, 3, 3], sha256=file_hash(path)))
    ref = dict(file=STORE, index=3, cameras=refs, sha256=digest([3, refs]))
    np.testing.assert_array_equal(load_frame(tmp_path, ref)["head"], images[3])
    assert metadata([2, 3, 3], BLOCK, BLOCK, encoding=None)["compressor"]["id"] == "zstd"


def test_export_reuses_only_complete_authenticated_camera_blocks(tmp_path, monkeypatch):
    from alpha_gym.data_engine.recording.frames import aligned_block
    from alpha_gym.data_engine.recording.rgb import RGBBlock
    from alpha_gym.data_engine.rua.archive import _rgb
    from alpha_gym.data_engine.util import rows

    from .test_rua_blocks import _store

    writer, images = _store(tmp_path, BLOCK + 1)
    writer.flush()
    refs = [row["frame"] for row in rows(tmp_path / "observations.jsonl")]
    streams = {cam: table.shape[1:] for cam, table in images.items()}
    assert aligned_block(tmp_path, refs[BLOCK:], streams) is None
    assert aligned_block(tmp_path, refs[1:], streams) is None

    def unexpected(*args):
        pytest.fail("Whole validated camera block was re-encoded")

    monkeypatch.setattr(RGBBlock, "encode", unexpected)
    target = tmp_path / "rgb.zip"
    with ZipFile(target, "w") as dst:
        _rgb(dst, tmp_path, refs[:BLOCK], streams, BLOCK, tmp_path)
    with ZipFile(target) as src:
        for camera in streams:
            chunk = tmp_path / STORE / camera / "0.0.0.0"
            assert src.read(f"frames/0/{camera}") == chunk.read_bytes()
    with pytest.raises(ValueError):
        aligned_block(tmp_path, [refs[0], *refs[2:]], streams)
    chunk.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt artifact"):
        aligned_block(tmp_path, refs[:BLOCK], streams)


@pytest.mark.parametrize("kind", ["constant", "motion", "sparse", "tall"])
def test_rgb_block_is_lossless_checked_and_does_not_change_input(kind):
    from alpha_gym.data_engine.recording.rgb import RGBBlock

    shape = (16, 1025 if kind == "tall" else 11, 13, 3)
    x = np.random.default_rng(17).integers(256, size=shape, dtype=np.uint8)
    if kind == "constant":
        x[:] = 0
    if kind == "sparse":
        x[1:, :10] = x[0, :10]
    x.flags.writeable = False
    rgb = RGBBlock(list(shape))
    data = rgb.encode(x)
    out = np.empty_like(x)
    rgb.decode(data, out=out)
    np.testing.assert_array_equal(x, out)
    assert data == rgb.encode(x)
    assert bytes(rgb.decode(data)) == x.tobytes()
    for bad in (data[:-1], data + b"x", bytes([data[0] ^ 1]) + data[1:], b""):
        with pytest.raises(ValueError):
            rgb.decode(bad)
    with pytest.raises(ValueError):
        RGBBlock([16, 12, 13, 3]).decode(data)


def test_private_stream_preserves_legacy_identity_and_rejects_damage(tmp_path):
    from alpha_gym.data_engine.recording.records import content_hash, read_records, write_records

    rows = [{"step": i, "goal": "杯", "joints": [-0.0, 1 + 2**-52, i]} for i in range(305)]
    old, new = tmp_path / "teacher.jsonl.gz", tmp_path / "teacher.ruat"
    with gzip.open(old, "wt", encoding="utf8") as stream:
        stream.writelines(encode(row) + "\n" for row in rows)
    with write_records(new) as write_row:
        for row in rows:
            write_row(row)
    assert content_hash(new) == content_hash(old)
    assert [encode(r) for r in read_records(new)] == [encode(r) for r in read_records(old)]
    data = new.read_bytes()
    for corrupted in (b"", data[:-1], data + b"x", data[:4] + b"\xff" * 8 + data[12:]):
        new.write_bytes(corrupted)
        with pytest.raises(ValueError):
            list(read_records(new))
