"""Offline Data Engine browser. All traces and media are generated in temporary folders."""

from __future__ import annotations

import io
import json
import shutil

import numpy as np
import pytest
from PIL import Image

from alpha_gym.dashboard.data_catalog import DataCatalog
from alpha_gym.dashboard.data_media import _cloud
from alpha_gym.data_engine.datasets.export import export
from alpha_gym.data_engine.util import write
from tests.fixtures.data_engine import record_episode


def test_exact_timing_and_aligned_media(tmp_path):
    path = tmp_path / "run/episodes/03-000/01"
    record_episode(path, masks=True)
    catalog = DataCatalog(tmp_path)
    index = catalog.catalog()
    assert not index["errors"] and index["groups"][0]["path"] == "run"
    (item,) = index["episodes"]
    key = item["id"]
    assert item["hasDepth"] and item["hasMasks"] and item["steps"] == 2
    assert item["run"] == "run" and item["branch"] == "01"
    assert index["tasks"] == [
        dict(id=item["taskKey"], env="libero_classic", task="libero_goal/0", episodes=1, successes=1)
    ]
    assert catalog.verify(key)["ok"]
    public = catalog.episode(key)
    assert public["depthSteps"] == [0, 2] and public["controlDt"] == 0.05
    assert len(public["frames"]) == 3 and len(public["actions"]) == 2
    assert public["masks"][0]["selected"] == 1
    assert public["masks"][0]["candidates"][1]["score"] == 0.3
    assert public["frames"][0]["timeNs"].isdigit()
    assert public["metadata"]["row"]["id"] == "03-000"
    assert public["result"] is None and public["audit"] is None and public["sealed"]
    assert public["coverage"] == dict(observations=3, actions=2, masks=2, maskSteps=1, depth=2)
    assert catalog.step(key, 1)["sources"]["action"] == dict(path="public/actions.jsonl", row=1)
    assert "calibration" not in catalog.step(key, 1)["sources"]
    assert catalog.step(key, 2)["sources"]["calibration"]["row"] == 1
    assert catalog.step(key, 0)["calls"][0]["receiptRow"] == 1
    assert catalog.step(key, 0)["calls"][1]["receiptRow"] == 0
    observations = catalog.schema(key)["files"][0]
    shape = {f["name"]: f["shape"] for f in observations["fields"]}
    assert shape["proprioception.robot0_joint_pos"] == [7]
    assert shape["proprioception.robot0_eef_pos"] == [3]
    assert catalog.step(key, 1)["calibration"] == {}
    assert catalog.step(key, 2)["action"] is None
    assert catalog.step(key, 0)["calibration"]["agentview"]["validPixels"] == 2
    assert catalog.frame(key, 2, "agentview", "rgb")[1].startswith(b"\xff\xd8")
    _, data = catalog.frame(key, 0, "agentview", "depth")
    np.testing.assert_array_equal(np.frombuffer(data, "<f4"), [2, 0, 0, 0, 0, 3])
    _, data = catalog.frame(key, 0, "agentview", "cloud")
    cloud = np.frombuffer(data, "<f4").reshape(-1, 6)
    np.testing.assert_allclose(cloud, np.array([[1, 1, 2, 0, 1, 0], [7.5, 4.5, 3, 0, 0, 0]]))
    mime, data = catalog.frame(key, 0, "agentview", "mask", call="b", mask=1)
    rgba = np.array(Image.open(io.BytesIO(data)))
    assert mime == "image/png" and rgba[0, 0, 3] == 0 and rgba[0, 1].tolist() == [255] * 4
    for step, camera, kind in (
        (0, "robot0_eye_in_hand", "mask"),
        (1, "agentview", "mask"),
        (1, "agentview", "depth"),
        (3, "agentview", "rgb"),
    ):
        with pytest.raises(FileNotFoundError):
            catalog.frame(key, step, camera, kind, call="b")
    fields = [f for file in catalog.schema(key)["files"] for f in file["fields"]]
    assert any(f["name"] == "agentview/depth" and f["shape"] == [2, 3] for f in fields)


def test_private_data_never_follows_export_or_stale_cache(tmp_path):
    source = tmp_path / "raw"
    record_episode(source, "benchmark_rgb")
    release = tmp_path / "release"
    export([source], release, "agent_tool_call", "benchmark_rgb", diagnostic=True)
    catalog = DataCatalog(tmp_path)
    items = {i["kind"]: i for i in catalog.catalog()["episodes"]}
    raw, asset = items["raw"]["id"], items["export"]["id"]
    assert catalog.source(asset) == source
    assert catalog.episode(raw)["exportIds"] == [asset]
    assert catalog.episode(asset)["metadata"] is None
    assert catalog.episode(raw, private=True)["depthSteps"] == [0, 2]
    assert catalog.step(raw, 1, private=True)["effects"]["success"] is True
    assert catalog.step(raw, 0, private=True)["world"]["world"]["secret"] == "private-world"
    for key, private in ((raw, False), (asset, True), (asset, False)):
        data = catalog.episode(key, private=private)
        assert not data["private"] and not data["depthSteps"]
        assert "private-reset" not in json.dumps(data)
        assert catalog.step(key, 0, private)["world"] is None
        assert "private/" not in json.dumps(catalog.schema(key, private))
        with pytest.raises(FileNotFoundError):
            catalog.frame(key, 0, "agentview", "depth", private)
    assert catalog.episode(asset)["samples"] == [dict(index=0, step=0, role="assets", row=None)]
    assert catalog.sample(asset, 0)["row"]["target"]["tool"] == "carry"
    with pytest.raises(FileNotFoundError):
        catalog.sample(asset, 1)
    assert catalog.verify(asset)["ok"]
    shutil.copytree(source, tmp_path / "duplicate")
    catalog.catalog(refresh=True)
    assert catalog.episode(asset)["sourceCount"] == 2
    assert not catalog.episode(raw)["exportIds"]
    with pytest.raises(ValueError, match="exactly one"):
        catalog.source(asset)
    # A portable release can be opened and verified with no source at all.
    portable = DataCatalog(release)
    (entry,) = portable.catalog()["episodes"]
    assert entry["sourceCount"] == 0 and portable.verify(entry["id"])["ok"]


def test_partial_and_empty_archives(tmp_path):
    write(tmp_path / "run/episode/metadata.json", dict(schema="alpha_gym.tamp/v1", profile="robot_rgbd"))
    write(tmp_path / "run/episode/failure.json", dict(status="error", reason="internal-error"))
    write(
        tmp_path / "public/manifest.json",
        dict(schema="alpha_gym.tamp.export/v1", episodes=0, samples=0, view="preference"),
    )
    (tmp_path / "public/samples.jsonl").touch()
    catalog = DataCatalog(tmp_path)
    data = catalog.catalog()
    assert len(data["groups"]) == 2 and not data["errors"]
    key = data["episodes"][0]["id"]
    assert not catalog.episode(key)["frames"] and not catalog.episode(key)["failure"]
    assert catalog.episode(key, True)["failure"]["reason"] == "internal-error"
    assert not catalog.verify(key)["ok"]
    with pytest.raises(ValueError):
        catalog.source(key)


def test_malformed_artifacts_and_indirect_paths(tmp_path):
    source = tmp_path / "run"
    record_episode(source)
    catalog = DataCatalog(tmp_path)
    key = catalog.catalog()["episodes"][0]["id"]
    with pytest.raises(FileNotFoundError):
        catalog.episode("../run")
    file = source / "public/rgb-000001.npz"
    original = tmp_path / "elsewhere"
    file.rename(original)
    file.symlink_to(original)
    with pytest.raises(ValueError, match="Indirect"):
        catalog.frame(key, 1, "agentview", "rgb")
    assert not catalog.verify(key)["ok"]
    file.unlink()
    file.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Checksum"):
        catalog.frame(key, 1, "agentview", "rgb")
    assert not catalog.verify(key)["ok"]
    (source / "public/actions.jsonl").write_text("{malformed\n")
    assert not catalog.verify(key)["ok"]
    target = tmp_path / "linked"
    target.symlink_to(source, target_is_directory=True)
    assert len(catalog.catalog(refresh=True)["episodes"]) == 1
    with pytest.raises(ValueError, match="Indirect"):
        DataCatalog(target).catalog()


def test_damaged_recording_retains_other_files_and_frames(tmp_path):
    path = tmp_path / "broken/episodes/03-000"
    record_episode(path, masks=True)
    for name in ("result.json", "public/rgb-000000.npz", "public/b.npz", "public/actions.jsonl"):
        (path / name).write_bytes(b"broken\n")
    catalog = DataCatalog(tmp_path)
    (item,) = catalog.catalog()["episodes"]
    key = item["id"]
    assert item["readError"] and not item["sealed"] and not item["sourceId"]
    data = catalog.episode(key, private=True)
    assert "result.json" in data["readError"] and "RGB" in data["readError"]
    assert len(data["frames"]) == 3 and data["cameras"] and not data["actions"]
    assert data["audit"]["safe"] and data["metadata"]["schema"] == "alpha_gym.tamp/v1"
    assert catalog.frame(key, 1, "agentview", "rgb")[1].startswith(b"\xff\xd8")
    assert catalog.step(key, 2)["sources"]["calibration"]["row"] == 1
    assert not catalog.verify(key)["ok"]


def test_equidistant_wrist_rays_and_sampling_limit():
    rgb = np.zeros((1, 2, 3), np.uint8)
    k = np.diag([2, 2, 1])
    pose = np.eye(4)
    pose[:3, 3] = [1, 2, 3]
    data = _cloud("left_wrist_0_rgb", rgb, np.ones((1, 2)), k, pose)
    points = np.frombuffer(data, "<f4").reshape(-1, 6)
    np.testing.assert_allclose(points[:, :3], [[1, 2, 4], [1 + np.tan(0.5), 2, 4]])
    side = 300
    data = _cloud("base_0_rgb", np.zeros((side, side, 3), np.uint8), np.ones((side, side)), k, pose)
    assert len(data) == 70000 * 6 * 4


def test_malformed_release_remains_verifiable(tmp_path):
    source = tmp_path / "source"
    record_episode(source)
    release = tmp_path / "release"
    export([source], release, "policy", "robot_rgbd", diagnostic=True)
    catalog = DataCatalog(release)
    (entry,) = catalog.catalog()["episodes"]
    key = entry["id"]
    assert catalog.verify(key)["ok"]
    assert catalog.sample(key, 1)["step"] == 1
    fields = [f for file in catalog.schema(key)["files"] for f in file["fields"]]
    assert any(f["name"] == "agentview/depth" and f["unit"] == "m" for f in fields)
    samples = release / "samples.jsonl"
    saved = samples.read_bytes()
    samples.write_text('{"malformed"\n')
    assert catalog.catalog(refresh=True)["errors"]
    assert not catalog.verify(key)["ok"]
    samples.write_bytes(saved)
    journal = release / "sample-000000/observations.jsonl"
    saved = journal.read_bytes()
    journal.write_text('{"broken"\n')
    assert catalog.catalog(refresh=True)["errors"]
    assert catalog.episode(key)["readError"] and not catalog.verify(key)["ok"]
    journal.write_bytes(saved)
    (release / "sample-000000/rgb-000000.npz").write_bytes(b"broken")
    catalog.catalog(refresh=True)
    assert catalog.episode(key)["readError"] and not catalog.verify(key)["ok"]


def test_preference_pairs_are_bound_to_distinct_programs_and_known_assets(tmp_path):
    source = tmp_path / "source"
    record_episode(source)
    release = tmp_path / "release"
    # Build a legacy release explicitly. The v2 exporter omits unmatched trajectories.
    export([source], release, "program", "robot_rgbd", diagnostic=True)
    (release / "samples.jsonl").write_text('{"chosen":"sample-000000","rejected":"sample-000001"}\n')
    shutil.copytree(release / "sample-000000", release / "sample-000001")
    manifest = json.loads((release / "manifest.json").read_bytes())
    write(release / "manifest.json", dict(manifest, view="preference", episodes=2, samples=1))
    catalog = DataCatalog(release)
    left, right = catalog.catalog()["episodes"]
    assert catalog.sample(left["id"], 0)["role"] == "chosen"
    assert catalog.sample(right["id"], 0)["role"] == "rejected"
    assert not catalog.verify(left["id"])["ok"]
    other_program = release / "sample-000001/program.json"
    write(other_program, dict(json.loads(other_program.read_bytes()), retry_limit=1))
    catalog.catalog(refresh=True)
    assert catalog.verify(left["id"])["ok"]
    (release / "samples.jsonl").write_text('{"chosen":"sample-000000","rejected":"../source"}\n')
    assert not catalog.verify(left["id"])["ok"]


@pytest.mark.parametrize(
    "journal,field,value",
    [
        ("actions", "action", [0] * 6),
        ("actions", "requested", [[0] * 7]),
        ("actions", "call_id", "unknown"),
        ("actions", "contract", "other"),
        ("calls", "parent_call_id", "a"),
        ("receipts", "end_step", 3),
    ],
)
def test_standalone_program_export_checks_action_and_call_contracts(tmp_path, journal, field, value):
    source, release = tmp_path / "raw", tmp_path / "release"
    record_episode(source)
    # The program view contains no action labels. The journals themselves must still be valid.
    export([source], release, "program", "robot_rgbd", diagnostic=True)
    path = release / "sample-000000" / f"{journal}.jsonl"
    lines = path.read_text().splitlines()
    lines[0] = json.dumps({**json.loads(lines[0]), field: value})
    path.write_text("\n".join(lines) + "\n")
    catalog = DataCatalog(release)
    (entry,) = catalog.catalog()["episodes"]
    assert not catalog.verify(entry["id"])["ok"]


def test_changed_label_blocks_source_lookup_and_missing_samples_fail_even_after_refresh(tmp_path):
    source, release = tmp_path / "raw", tmp_path / "release"
    record_episode(source)
    export([source], release, "agent_tool_call", "robot_rgbd", diagnostic=True)
    catalog = DataCatalog(tmp_path)
    key = next(row["id"] for row in catalog.catalog()["episodes"] if row["kind"] == "export")
    assert catalog.source(key) == source
    samples = release / "samples.jsonl"
    # Same asset, step, offset and byte count but a different training label.
    samples.write_bytes(samples.read_bytes().replace(b'"tool":"carry"', b'"tool":"other"'))
    with pytest.raises(ValueError, match="changed"):
        catalog.sample(key, 0)
    with pytest.raises(ValueError, match="changed"):
        catalog.source(key)
    assert not catalog.verify(key)["ok"]
    catalog.catalog(refresh=True)
    assert not catalog.verify(key)["ok"]
    samples.write_text("")
    manifest = release / "manifest.json"
    write(manifest, dict(json.loads(manifest.read_bytes()), samples=0))
    catalog.catalog(refresh=True)
    assert not catalog.verify(key)["ok"]
