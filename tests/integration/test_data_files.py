"""Exercise the local file inspector with real journals under an isolated temporary root."""

import io
import json
from hashlib import sha256

import numpy as np
from PIL import Image

from alpha_gym.data_engine.util import write
from tests.fixtures.data_engine import record_episode

from .test_data_api import api as api


def _files(inventory):
    return {file["path"]: file for file in inventory["files"]}


def _url(file):
    return "files/" + file["id"]


def test_file_inventory_and_recheck_private_on_every_route(api):
    loader = api.request
    path = f"episodes/{api.ids['raw']}/files"
    public = _files(loader(path))
    private = _files(loader(path + "?private=1"))
    actual = {p.relative_to(api.raw).as_posix(): p.stat().st_size for p in api.raw.rglob("*") if p.is_file()}
    assert {name: f["size"] for name, f in private.items()} == actual
    assert public.keys() == {k for k in actual if k.startswith("public/") or k == "metadata.json"}
    assert loader(_url(public["public/actions.jsonl"]))["status"] == "empty"
    world = _url(private["private/world.jsonl"])
    assert loader(world + "/records?private=1")["rows"][0]["value"]["world"]["marker"] == "private world"
    depth = _url(private["private/depth-000000.npz"])
    meta = loader(depth + "?private=1")
    assert meta["checksum"] == "verified" and meta["role"] == "private"
    array = next(a for a in meta["arrays"] if a["preview"] == "depth")
    endpoint = depth + "/arrays/" + array["id"]
    assert loader(endpoint + "?limit=1&private=1")["values"] == [1.0]
    assert loader(endpoint + "/preview?private=1")[1].startswith(b"\x89PNG")
    for route in (world, world + "/records", depth, endpoint, endpoint + "/preview"):
        loader(route, status=404)
        loader(route + "?private=0", status=404)
    for query in ("?private=2", "?private=0&private=1", "?path=private/world.jsonl"):
        loader(path + query, status=400)
    loader("files/unknown", status=404)
    loader("catalog?refresh=1")
    loader(world + "?private=1", status=404)


def test_shared_run_and_release_files_and_sample_links(api):
    catalog = api.request("catalog")
    paths = {g["kind"]: f"groups/{g['id']}/files" for g in catalog["groups"]}
    batch = api.raw.parent.parent
    write(batch / "splits/pilot.json", [{"id": "00-000"}])
    write(batch / "ranking.json", {"rank": 1})
    write(batch / "other.json", {"unrelated": True})
    assert api.request(paths["raw"])["files"] == []
    shared = _files(api.request(paths["raw"] + "?private=1"))
    assert shared.keys() == {"ranking.json", "splits/pilot.json"}
    ranking = _url(shared["ranking.json"])
    api.request(ranking + "/records", status=404)
    assert api.request(ranking + "/records?private=1")["rows"][0]["value"] == {"rank": 1}
    release = _files(api.request(paths["export"]))
    assert release.keys() == {"manifest.json", "samples.jsonl"}
    sample = api.request(_url(release["samples.jsonl"]) + "/records?row=0")["rows"][0]
    assert sample["episodeRefs"] == [dict(id=api.ids["export"], name="sample-000000", role="assets")]
    asset = _files(api.request(f"episodes/{api.ids['export']}/files?private=1"))
    assert all(f["role"] == "public" for f in asset.values())
    row = api.request(_url(asset["observations.jsonl"]) + "/records")["rows"][0]
    assert row["refs"] == [dict(id=asset["rgb-000000.npz"]["id"], path="rgb-000000.npz")]


def test_exact_raw_jsonl_paging_search_sort_step_and_invalidation(api):
    journal = api.raw / "private/world.jsonl"
    lines = [
        f'{{ "step": {i * 2}, "time_ns": 1234567890123456789, "world": {{"x": {102 - i}}}, "s":"值{i}" }}\r\n'
        for i in range(103)
    ]
    journal.write_bytes("".join(lines).encode())
    file = _files(api.request(f"episodes/{api.ids['raw']}/files?private=1"))["private/world.jsonl"]
    info = api.request(_url(file) + "?private=1")
    assert info["count"] == 103 and info["checksum"] == "mismatch"
    fields = {f["name"]: f for f in info["fields"]}
    assert fields["world.x"]["dtype"] == "integer" and fields["time_ns"]["unit"] == "ns"
    path = _url(file) + "/records?private=1"
    page = api.request(path)
    assert len(page["rows"]) == page["limit"] == 50 and page["total"] == 103
    page = api.request(path + "&step=202")
    assert page["matched"] == 101 and page["offset"] == 100 and len(page["rows"]) == 3
    assert page["rows"][1]["raw"] == lines[101]
    assert page["rows"][1]["value"]["time_ns"] == "1234567890123456789"
    assert api.request(path + "&step=201")["matched"] is None
    page = api.request(path + "&sort=step&order=desc&row=0")
    assert page["matched"] == 0 and page["offset"] == 100
    assert api.request(path + "&sort=world.x&limit=1")["rows"][0]["index"] == 102
    assert api.request(path + "&q=%E5%80%BC101")["total"] == 1
    for bad in ("&limit=201", "&offset=-2", "&order=unknown", "&row=1&step=2"):
        api.request(path + bad, status=400)
    journal.write_text(lines[0] + "not json\n" + lines[1])
    rows = api.request(path)["rows"]
    assert len(rows) == 3 and rows[1]["error"] and rows[2]["step"] == 2
    assert api.request(_url(file) + "?private=1")["status"] == "damaged"


def test_nested_fields_late_optional_keys_and_lossless_timestamps(api):
    write(api.raw / "private/uncertain.json", {"reason": "interrupted"})
    path = api.raw / "private/world.jsonl"
    stamp = 1234567890123456789
    record = {"history": [{}, {"observation": {"values": [{"robot": {"clock": {"time_ns": stamp}}}]}}]}
    path.write_text("{}\n" * 101 + json.dumps(record))
    files = _files(api.request(f"episodes/{api.ids['raw']}/files?private=1"))
    assert files["private/uncertain.json"]["status"] == "available"
    path_url = _url(files["private/world.jsonl"])
    info = api.request(path_url + "?private=1")
    assert not info["schemaTruncated"]
    field = next(
        f for f in info["fields"] if f["name"] == "history[].observation.values[].robot.clock.time_ns"
    )
    assert field["unit"] == "ns" and field["example"] == str(stamp)
    last = api.request(path_url + "/records?row=101&private=1")["rows"][-1]
    assert last["value"]["history"][1]["observation"]["values"][0]["robot"]["clock"]["time_ns"] == str(stamp)
    path.write_text(json.dumps({str(i): i for i in range(600)}))
    info = api.request(path_url + "?private=1")
    assert info["schemaTruncated"] and info["errors"] and len(info["fields"]) == 512


def test_inspect_arrays_and_referenced_previews(api):
    raw = api.raw.parent / "03-000"
    record_episode(raw, masks=True)
    entry = next(e for e in api.request("catalog?refresh=1")["episodes"] if e["name"] == "03-000")
    files = _files(api.request(f"episodes/{entry['id']}/files"))
    assert files["public/b.npz"]["callId"] == "b"
    receipt = api.request(_url(files["public/receipts.jsonl"]) + "/records")["rows"][0]
    assert receipt["refs"][0]["id"] == files["public/b.npz"]["id"]
    for file, key, kind in (
        ("rgb-000000.npz", "agentview", "rgb"),
        ("depth-000000.npz", "agentview/depth", "depth"),
        ("b.npz", "mask_0", "mask"),
    ):
        endpoint = _url(files["public/" + file])
        meta = api.request(endpoint)
        assert meta["step"] == 0 and meta["checksum"] == "verified"
        array = next(a for a in meta["arrays"] if a["name"] == key)
        assert array["camera"] == "agentview" and array["preview"] == kind
        assert array["example"] is not None
        endpoint += "/arrays/" + array["id"]
        headers, png = api.request(endpoint + "/preview")
        assert headers.get_content_type() == "image/png"
        image = Image.open(io.BytesIO(png))
        assert image.size == (3, 2)
        data = api.request(endpoint + "?offset=1&limit=2")
        assert len(data["values"]) == 2
        if kind == "depth":
            assert data["values"] == [7.0, "nan"] and data["unit"] == "m"
            assert image.getpixel((1, 0)) == (0, 0, 0)
        if kind == "mask":
            assert image.getpixel((0, 0)) == 255 and image.getpixel((1, 0)) == 0
        if kind == "rgb":
            assert image.getpixel((0, 0)) == (0, 255, 0)
        api.request(endpoint + "?limit=4097", status=400)


def test_empty_npz_member_and_object_array_rejection(api):
    frame = api.raw / "public/rgb-000000.npz"
    journal = frame.with_name("observations.jsonl")
    record = json.loads(journal.read_text())

    def replace(array):
        np.savez(frame, sample=array)
        record["frame"]["sha256"] = sha256(frame.read_bytes()).hexdigest()
        journal.write_text(json.dumps(record) + "\n")
        files = _files(api.request(f"episodes/{api.ids['raw']}/files"))
        return _url(files["public/rgb-000000.npz"])

    endpoint = replace(np.empty((0, 3)))
    (array,) = api.request(endpoint)["arrays"]
    assert array["total"] == 0 and array["example"] is None
    assert api.request(endpoint + "/arrays/" + array["id"])["values"] == []
    broken = api.request(replace(np.array([None], dtype=object)))
    assert broken["checksum"] == "verified" and broken["status"] == "damaged"


def test_missing_corrupt_symlink_and_unrelated_content_are_isolated(api):
    path = f"episodes/{api.ids['raw']}/files"
    folder = api.raw / "public"
    (folder / "notes.json").write_text('{"stray":"sensitive"}')
    (folder / "link.json").symlink_to(api.raw / "result.json")
    (folder / "links").symlink_to(api.raw / "private", target_is_directory=True)
    frame = folder / "rgb-000000.npz"
    frame.unlink()
    files = _files(api.request(path))
    assert files["public/rgb-000000.npz"]["status"] == "missing"
    assert all(not p.startswith("public/link") for p in files)
    assert files["public/notes.json"]["status"] == "unsupported"
    api.request(_url(files["public/notes.json"]) + "/records", status=400)
    frame.write_bytes(b"not a zip")
    file = _url(_files(api.request(path))["public/rgb-000000.npz"])
    detail = api.request(file)
    assert detail["status"] == "damaged" and detail["checksum"] == "mismatch"
    log = folder / "calls.jsonl"
    log.unlink()
    log.symlink_to(api.raw / "private/world.jsonl")
    api.request(_url(files["public/calls.jsonl"]) + "/records", status=400)
    assert api.request(_url(files["metadata.json"]))["status"] == "available"
    (api.raw / "result.json").unlink()
    assert api.request(path)["sealed"] is False
