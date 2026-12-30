"""Raw lossless depth, privacy boundaries, legacy imports and the offline inspector."""

import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from alpha_gym.data_engine.datasets import load_depth
from alpha_gym.data_engine.recording import depth, space
from alpha_gym.data_engine.recording.trace import TraceRecorder
from alpha_gym.data_engine.rua.archive import Episode, pack
from alpha_gym.data_engine.util import append, rows
from tests.fixtures.data_engine import record_episode

from .test_rua_sensors import arrays
from .test_rua_training import tiny_episode


def _rewrite_depth(public):
    journal = public / "calibration.jsonl"
    records = list(rows(journal))
    journal.unlink()
    for row in records:
        step = row["step"]
        src = load_depth(public, row["artifact"], step)
        cameras = {}
        for key, v in src.items():
            cam, field = key.split("/")
            cameras.setdefault(cam, {})[field] = v
        ref = depth.save_depth(public, step, cameras)
        append(journal, dict(step=step, artifact=ref))


@pytest.mark.parametrize("dtype", ["<f2", ">f2", "<f4", ">f4", "<f8", ">f8"])
def test_raw_depth_round_trip_is_bit_exact(tmp_path, dtype):
    cameras, streams = arrays(dtype, True, "robot_base")
    ref = depth.save_depth(tmp_path, 7, cameras)
    assert ref["file"] == "depth-000007.dz"
    data = load_depth(tmp_path, ref, 7, streams=streams)
    assert len(data.files) == 5
    for name, field in cameras["wrist"].items():
        a, b = np.asarray(field), data["wrist/" + name]
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    with pytest.raises(ValueError, match="geometry"):
        load_depth(tmp_path, ref, 7, streams={"wrist": (9, 13, 3)})


def test_legacy_and_compact_publish_the_same_episode(tmp_path, monkeypatch):
    public = tmp_path / "public"
    profile = tiny_episode(public)
    a, b = tmp_path / "legacy.rua", tmp_path / "compact.rua"
    pack(public, a, profile)
    _rewrite_depth(public)
    monkeypatch.setattr(
        "alpha_gym.data_engine.rua.archive.encode_depth", lambda *_: pytest.fail("Re-encoded a depth block")
    )
    pack(public, b, profile)
    assert b.read_bytes() == a.read_bytes()
    with Episode(b) as episode:
        assert episode.verify()["steps"] == 5


@pytest.mark.parametrize("profile,side", [("benchmark_rgb", "private"), ("robot_rgbd", "public")])
def test_boundary_routes_depth_once_and_never_writes_it_on_the_rgb_side(tmp_path, profile, side):
    cameras, _ = arrays("<f4", True, "robot_base")
    recorder = TraceRecorder(tmp_path, profile, None, block_rgb=True)
    try:
        recorder.tick, recorder.calibration = 5, cameras
        recorder.boundary()
        recorder.boundary()
    finally:
        recorder.close()
    assert list(tmp_path.rglob("depth-*")) == [tmp_path / side / "depth-000005.dz"]
    (row,) = rows(tmp_path / side / "calibration.jsonl")
    assert load_depth(tmp_path / side, row["artifact"], row["step"])["wrist/frame"].item() == "robot_base"


def test_corruption_geometry_and_unsafe_references_are_rejected(tmp_path):
    cameras, _ = arrays(">f4", True, "base")
    ref = depth.save_depth(tmp_path, 7, cameras)
    path = tmp_path / ref["file"]
    raw = path.read_bytes()
    for bad in (
        b"",
        b"AGDX" + raw[4:],
        raw[:4] + b"\xff\xff" + raw[6:],
        raw.replace(b"wrist", b"../xx", 1),
        raw.replace(b"[13,9,3]", b"[13,0,3]", 1),
        raw[:-1],
        raw + b"x",
    ):
        with pytest.raises(ValueError):
            depth.decode_observation(bad)
    for invalid in (dict(ref, file="../" + path.name), dict(ref, pose=[]), dict(ref, sha256="0" * 64)):
        with pytest.raises(ValueError):
            load_depth(tmp_path, invalid, 7)
    for step in (True, -1, 5, None):
        with pytest.raises(ValueError):
            load_depth(tmp_path, ref, step)
    path.rename(tmp_path / "other")
    path.symlink_to(tmp_path / "other")
    with pytest.raises(ValueError):
        load_depth(tmp_path, ref, 7)


def test_writer_rejects_extra_fields_oversize_and_low_space(tmp_path, monkeypatch):
    cameras, _ = arrays("<f4", True, "base")
    for extra in (dict(segmentation="private"), dict(frame=np.array(object())), dict(depth_valid=np.eye(4))):
        with pytest.raises(ValueError):
            depth.save_depth(tmp_path, 0, {"wrist": dict(cameras["wrist"], **extra)})
    with monkeypatch.context() as patch:
        patch.setattr(depth, "MAX_BYTES", 128)
        with pytest.raises(ValueError, match="Oversized"):
            depth.save_depth(tmp_path, 0, cameras)
    monkeypatch.setattr(space.shutil, "disk_usage", lambda _: SimpleNamespace(free=space.GIB))
    with space.collection_budget(tmp_path, 1), pytest.raises(OSError, match="disk reserve"):
        depth.save_depth(tmp_path, 0, cameras)
    assert not list(tmp_path.iterdir())


def test_dashboard_inspects_depth_and_rejects_corruption(tmp_path):
    from alpha_gym.dashboard.data_catalog import DataCatalog
    from alpha_gym.dashboard.data_files import DataFiles

    episode = tmp_path / "run/episodes/03-000/01"
    record_episode(episode)
    _rewrite_depth(episode / "public")
    catalog = DataCatalog(tmp_path)
    (item,) = catalog.catalog()["episodes"]
    key = item["id"]
    files = DataFiles(catalog)
    path = "public/depth-000000.dz"
    token = next(f["id"] for f in files.inventory(key)["files"] if f["path"] == path)
    info = files.info(token)
    assert info["format"] == "Depth" and info["checksum"] == "verified"
    assert "agentview" in catalog.step(key, 0)["calibration"]
    name = next(a["id"] for a in info["arrays"] if a["name"] == "agentview/depth")
    assert files.array(token, name, limit=2)["values"] == [2, 7]
    image = Image.open(io.BytesIO(files.array(token, name, preview=True)))
    assert image.size == (3, 2)
    (episode / path).write_bytes(b"corrupt")
    assert files.info(token)["status"] == "damaged"
    with pytest.raises(ValueError, match="checksum"):
        files.array(token, name)
