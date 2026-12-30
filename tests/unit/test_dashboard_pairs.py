"""Pair provenance, interval ownership and portable controller exports."""

from shutil import copytree
from unittest.mock import Mock

import pytest

from alpha_gym.dashboard.data_catalog import DataCatalog
from alpha_gym.dashboard.data_files import DataFiles
from alpha_gym.dashboard.server import ReplayServer
from alpha_gym.data_engine.datasets.export import records
from alpha_gym.data_engine.tasks import generate_pairs
from alpha_gym.data_engine.util import append, rows, write
from tests.fixtures.dashboard_pairs import record_pair, record_trial


def test_paired_private_report_and_controller_step_boundaries(tmp_path):
    record_pair(tmp_path)
    data = DataCatalog(tmp_path)
    files = DataFiles(data)
    catalog = data.catalog()
    assert not catalog["errors"]
    episodes = catalog["episodes"]
    assert len(episodes) == 3 and len({item["pairId"] for item in episodes}) == 1
    item = next(item for item in episodes if item["member"] == "B" and item["arm"] == "C")
    key = item["id"]
    public = data.episode(key)
    assert item["hasSegments"] and len(public["controllerSegments"]) == 2
    assert "pairedSummary" not in public and "intervention" not in public["metadata"]["row"]
    private = data.episode(key, private=True)
    assert private["pairedSummary"] == dict(
        attempts=8,
        wins=1,
        pairs=4,
        passed=0,
        missing=6,
        errors=0,
        recovered=0,
        opportunities=1,
        episodeRecovery="Failed",
    )
    assert "intervention" in private["metadata"]["row"]
    child = next(item for item in episodes if item["phase"] == "branch")
    assert data.episode(child["id"], private=True)["pairedSummary"] is None
    visible = {f["path"] for f in files.inventory(key)["files"]}
    assert "public/controller_segments.jsonl" in visible
    diagnostics = {f["path"]: f["id"] for f in files.inventory(key, private=True)["files"]}
    for path in ("metadata.json", "private/controller_intents.jsonl"):
        assert path not in visible
        with pytest.raises(FileNotFoundError):
            files.info(diagnostics[path])
    for tick, index in enumerate((0, 1, 1, 1)):
        frame = data.step(key, tick)
        assert frame["controllerSegment"] == public["controllerSegments"][index]
        assert frame["controllerSegment"]["caller"] == "controller"
        assert frame["sources"]["controller"] == dict(path="public/controller_segments.jsonl", row=index)
    assert data.step(key, 4)["controllerSegment"] is None
    with pytest.raises(ValueError, match="Offline playback"):
        data.source(key)


def test_portable_controller_export_and_tampering(tmp_path):
    raw, release = tmp_path / "raw", tmp_path / "release"
    record_pair(raw)
    path = next((raw / "libero_classic/search/C").iterdir())
    public = copytree(path / "public", release / "sample-000000")
    stream = public / "controller_segments.jsonl"
    for part in rows(stream):
        append(release / "samples.jsonl", dict(assets=public.name, **part))
    write(
        release / "manifest.json",
        dict(
            schema="alpha_gym.tamp.export/v1",
            profile="benchmark_rgb",
            episodes=1,
            samples=2,
            view="controller_segment",
        ),
    )
    data = DataCatalog(release)
    (item,) = data.catalog()["episodes"]
    key = item["id"]
    assert [s["step"] for s in data.episode(key)["samples"]] == [0, 1]
    assert data.verify(key)["ok"]
    records = list(rows(stream))
    stream.unlink()
    for part in records:
        append(stream, dict(part, caller="agent"))
    data.catalog(refresh=True)
    result = data.verify(key)
    assert not result["ok"] and "ownership" in result["message"]


def test_data_root_only_redirects_the_offline_catalog(tmp_path):
    root = tmp_path / "paired-run"
    root.mkdir()
    with ReplayServer(0, repository=tmp_path, manager=Mock(), data_root=root) as server:
        assert server.data_api.root == root
        assert server.output_root == tmp_path / "outputs"
        assert server.recording_root == tmp_path / "outputs/interactive"
    link = tmp_path / "indirect"
    link.symlink_to(root)
    for path in (link, tmp_path / "missing"):
        with pytest.raises(ValueError, match="--data-root"):
            ReplayServer(0, repository=tmp_path, manager=Mock(), data_root=path)


def test_pair_scope_and_heldout_embargo(tmp_path):
    root = tmp_path / "registered"
    manifest = generate_pairs()
    write(root / "manifest.json", manifest)
    base = root / "libero_classic"
    cases = [r for r in manifest["records"] if r["case"]["env_id"] == base.name]
    for role in ("search", "validation", "production", "test_scene"):
        row = next(r for r in cases if r["role"] == role)
        record_trial(base / role / "C" / row["id"], row, 2, profile="robot_rgbd")
        record_trial(root / "branches" / row["id"] / "retry", row, 2, True, profile="robot_rgbd")
    source = base / "search/C" / cases[0]["id"]
    copytree(source, root / "scratch" / "probe")
    copytree(source, base / "search/E" / cases[0]["id"])
    copytree(source, root / "private" / "copy")
    copytree(source, base / "validation/C" / cases[0]["id"])
    for folder in (root, tmp_path):
        data = DataCatalog(folder)
        catalog = data.catalog()
        assert len(catalog["errors"]) == 1 and "schedule" in catalog["errors"][0]
        assert len(catalog["episodes"]) == 5
        assert all(e["offlineOnly"] and e["role"] != "test_scene" for e in catalog["episodes"])
        assert {e["role"] for e in catalog["episodes"] if e["branch"]} == {"search", "validation"}
    report = [dict(case=r["id"], arm=arm) for r in cases if r["role"] == "test_scene" for arm in "ABCD"]
    write(base / "reports/test_scene.json", report[:-1])
    assert len(data.catalog(refresh=True)["episodes"]) == 5
    write(base / "reports/test_scene.json", report)
    (heldout,) = [e for e in data.catalog(refresh=True)["episodes"] if e["role"] == "test_scene"]
    assert heldout["phase"] == "test" and heldout["arm"] == "C"
    with pytest.raises(ValueError, match="Offline playback"):
        data.source(heldout["id"])


def test_pair_export_rejects_mislabelled_or_private_data(tmp_path):
    manifest = generate_pairs()
    write(tmp_path / "manifest.json", manifest)
    row = next(
        r
        for r in manifest["records"]
        if r["case"]["env_id"] == "libero_classic" and r["role"] == "production"
    )
    source = tmp_path / "libero_classic/production/C" / row["id"]
    record_trial(source, row, 2, profile="robot_rgbd")
    release = tmp_path / "exports/libero_classic/C/agent_tool_call"
    public = copytree(source / "public", release / "sample-000000")
    (target,) = records(public, "agent_tool_call")
    write(
        release / "manifest.json",
        dict(
            schema="alpha_gym.tamp.export/v1",
            profile="robot_rgbd",
            episodes=1,
            samples=1,
            view="agent_tool_call",
            roles=["production"],
            diagnostic=False,
        ),
    )
    file = release / "samples.jsonl"
    append(file, dict(assets=public.name, **target))
    data = DataCatalog(tmp_path)
    (item,) = [e for e in data.catalog()["episodes"] if e["kind"] == "export"]
    assert item["sourceCount"] == 1 and item["offlineOnly"]
    with pytest.raises(ValueError, match="Offline playback"):
        data.source(item["id"])
    file.unlink()
    append(file, dict(assets=public.name, **target, hidden=row["intervention"]))
    after = data.catalog(refresh=True)
    assert len(after["errors"]) == 1 and "production labels" in after["errors"][0]
    assert all(group["kind"] == "raw" for group in after["groups"])
    with pytest.raises(FileNotFoundError):
        data.sample(item["id"], 0)
