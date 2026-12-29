"""Loopback tests with real Data Engine journals and a simulator-free replay double."""

import json
from dataclasses import asdict
from http.client import HTTPConnection
from threading import Thread
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import numpy as np
import pytest

from alpha_gym import ActionSpec
from alpha_gym.dashboard.data_replay import ReplayManager
from alpha_gym.data_engine.cases import example
from alpha_gym.data_engine.datasets.export import export
from alpha_gym.data_engine.execution.observations import CAMERAS
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs
from alpha_gym.data_engine.recording import Recorder
from alpha_gym.data_engine.util import digest, write

if TYPE_CHECKING:
    from alpha_gym.dashboard.server import ReplayServer
else:
    from tools.replay_server import ReplayServer


def _record(folder):
    """An RGB diagnostic with private depth and one tool decision before motion."""
    row = example(0, 0)
    profile = "benchmark_rgb"
    write(
        folder / "metadata.json",
        dict(schema="alpha_gym.tamp/v1", row=row, phase="diagnostic", profile=profile),
    )
    write(folder / "audit.json", dict(physical_digest="reset", safe=True, fingerprint="scene"))
    rec = Recorder(folder, profile, ActionSpec("joint", (18,), "float64", "joint"))
    specs = registry("dual_franka", profile)
    program = asdict(next(programs("placed", profile, specs, {})))
    write(rec.public / "program.json", program)
    write(
        rec.public / "tools.json",
        dict(tools=[asdict(s) for s in specs.values()], providers={}, contract="joint"),
    )
    frames = {name: {"rgb": np.zeros((3, 4, 3), np.uint8)} for name in CAMERAS["dual_franka"]}
    calibration = {
        name: dict(depth=np.ones((3, 4)), intrinsics=np.eye(3), extrinsics=np.eye(4)) for name in frames
    }
    obs = dict(cameras=frames, instruction="Move one block.", proprioception=np.zeros(16))
    rec.observe(obs, calibration, {"marker": "private world"}, {})
    rec.begin(
        dict(
            call_id="c1",
            caller="agent",
            parent_call_id=None,
            tool="observe",
            observation_step=0,
            start_step=0,
        )
    )
    rec.end(dict(call_id="c1", steps_executed=0, end_step=0, result={"status": "success"}))
    rec.seal(
        dict(
            profile=profile,
            case=row["id"],
            program=digest(program),
            reset="reset",
            qualified=True,
            success=False,
            phase="diagnostic",
        )
    )


@pytest.fixture
def api(tmp_path):
    raw = tmp_path / "outputs/batch/episodes/00-000"
    _record(raw)
    export([raw], tmp_path / "outputs/release", "feasibility", "benchmark_rgb", diagnostic=True)
    live = Mock()
    with ReplayServer(0, repository=tmp_path, manager=live) as server:
        thread = Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.01), daemon=True)
        thread.start()

        def request(path, *, method="GET", payload=None, headers=None, status=200):
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            headers = dict(headers or {})
            body = None
            if payload is not None:
                body = json.dumps(payload)
                headers.setdefault("Content-Type", "application/json")
            try:
                connection.request(method, "/api/data-engine/" + path, body=body, headers=headers)
                response = connection.getresponse()
                data = response.read()
                assert response.status == status, (method, path, data)
                assert response.getheader("Cache-Control") == "no-store"
                if method != "HEAD" and response.headers.get_content_type() == "application/json":
                    return json.loads(data)
                return response.headers, data
            finally:
                connection.close()

        try:
            entries = {row["kind"]: row["id"] for row in request("catalog?refresh=1")["episodes"]}
            yield SimpleNamespace(server=server, request=request, raw=raw, ids=entries, live=live)
        finally:
            server.shutdown()
            thread.join()


def test_absent_query_is_empty_but_nonempty_fields_stay_strict(api):
    expected = api.request("catalog?refresh=0")["episodes"]
    assert expected
    for path in ("catalog", "catalog?"):
        assert api.request(path)["episodes"] == expected
    for query in ("refresh", "refresh=", "&", "refresh=1&", "refresh=0&refresh=1"):
        assert "error" in api.request("catalog?" + query, status=400)


def test_browse_public_private_and_release(api):
    path = "episodes/" + api.ids["raw"]
    copy = "episodes/" + api.ids["export"]
    assert api.request(copy)["sourceId"] == api.ids["raw"]
    assert api.request(copy + "/samples/0")["row"]["call"]["tool"] == "observe"
    assert api.request(path + "/steps/0")["world"] is None
    assert api.request(path + "/steps/0?private=1")["world"]["world"]["marker"] == "private world"
    assert api.request(copy + "/steps/0?private=1")["world"] is None
    schema = api.request(path + "/schema")
    assert all(item["path"].startswith("public/") for item in schema["files"])
    frame = path + "/frames/0/rgb?camera=base_0_rgb"
    headers, jpeg = api.request(frame)
    assert headers.get_content_type() == "image/jpeg" and jpeg.startswith(b"\xff\xd8")
    headers, data = api.request(frame, method="HEAD")
    assert int(headers["Content-Length"]) == len(jpeg) and data == b""
    depth = "/frames/0/depth?camera=base_0_rgb"
    api.request(path + depth, status=404)
    api.request(copy + depth + "&private=1", status=404)
    headers, pixels = api.request(path + depth + "&private=1")
    assert headers.get_content_type() == "application/octet-stream"
    np.testing.assert_array_equal(np.frombuffer(pixels, dtype="<f4"), np.ones(12))


def test_verify_integrity_and_refuse_changed_replay_source(api):
    for id in api.ids.values():
        assert api.request(f"episodes/{id}/verify", method="POST")["ok"]
    (api.raw / "public/actions.jsonl").write_text("{}\n")
    result = api.request(f"episodes/{api.ids['raw']}/verify", method="POST")
    assert not result["ok"] and "checksum" in result["message"]
    for id in api.ids.values():
        api.request("replays", method="POST", payload={"episode": id}, status=400)


def test_unsealed_attempt_is_listed_but_cannot_start_replay(api):
    failure = api.raw.parent / "00-001"
    write(
        failure / "metadata.json",
        dict(schema="alpha_gym.tamp/v1", row=example(0, 1), profile="benchmark_rgb"),
    )
    write(failure / "failure.json", dict(status="error", reason="diagnostic error", success=False))
    episodes = api.request("catalog?refresh=1")["episodes"]
    entry = next(e for e in episodes if e["caseId"] == "00-001")
    assert entry["status"] == "error" and entry["sourceId"] is None
    path = "episodes/" + entry["id"]
    assert api.request(path)["failure"] is None
    assert api.request(path + "?private=1")["failure"]["reason"] == "diagnostic error"
    assert not api.request(path + "/verify", method="POST")["ok"]
    api.request("replays", method="POST", payload={"episode": entry["id"]}, status=400)


def test_invalid_paths_queries_and_origins_do_not_start_replay(api):
    replay = api.server.data_api.replays = Mock(spec=ReplayManager)
    episode = api.ids["raw"]
    for path in (
        "episodes/../private",
        "episodes/%2e%2e%2fsecret",
        "episodes/unknown",
        f"episodes/{episode}/steps/5",
    ):
        assert "error" in api.request(path, status=404)
    for path in (
        "catalog?refresh=yes",
        "catalog?path=outputs",
        f"episodes/{episode}?private=0&private=1",
        f"episodes/{episode}/frames/0/rgb?camera=..%2Fprivate",
        "replays/job/frames/0?camera=base&camera=other",
    ):
        assert "error" in api.request(path, status=400)
    api.request("catalog", headers={"Host": "invalid.example"}, status=403)
    foreign = {"Origin": "https://invalid.example"}
    api.request("replays", method="POST", headers=foreign, payload={"episode": episode}, status=403)
    api.request("replays/job", method="DELETE", headers=foreign, status=403)
    for invalid in ({}, {"episode": ["id"]}, {"episode": "../unlisted"}):
        api.request("replays", method="POST", payload=invalid, status=400)
    api.request("replays", method="POST", payload={"episode": "unknown"}, status=404)
    api.request("replays/job/command", method="POST", payload={"command": "step"}, status=400)
    assert not replay.mock_calls


def test_export_replay_uses_only_matched_source_and_leaves_live_untouched(api):
    replay = api.server.data_api.replays = Mock(spec=ReplayManager)
    replay.start.return_value = dict(id="job", status="starting")
    origin = {"Origin": f"http://127.0.0.1:{api.server.server_port}"}
    payload = {"episode": api.ids["export"]}
    job = api.request("replays", method="POST", payload=payload, headers=origin, status=202)
    replay.start.assert_called_once_with(api.raw.resolve())
    replay.start.side_effect = RuntimeError("Another replay is running.")
    api.request("replays", method="POST", payload=payload, status=409)
    path = "replays/" + job["id"]
    replay.status.return_value = dict(status="running", step=1)
    assert api.request(path)["step"] == 1
    replay.status.assert_called_once_with("job")
    replay.command.return_value = dict(status="paused")
    assert api.request(path + "/command", method="POST", payload={"command": "pause"})["status"] == "paused"
    replay.command.assert_called_once_with("job", "pause")
    replay.frame.return_value = b"jpeg"
    headers, data = api.request(path + "/frames/1?camera=base_0_rgb")
    assert headers.get_content_type() == "image/jpeg" and data == b"jpeg"
    replay.frame.assert_called_once_with("job", 1, "base_0_rgb")
    replay.stop.return_value = dict(status="cancelled")
    assert api.request(path, method="DELETE")["status"] == "cancelled"
    replay.stop.assert_called_once_with("job")
    assert not api.live.mock_calls
