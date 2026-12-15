"""Drive shared PyBullet presets through the dashboard HTTP interface."""

import http.client
import json
import sys
from threading import Thread
from time import monotonic, sleep

import pytest

from tools.replay_server import ReplayServer


@pytest.fixture(scope="module")
def dashboard():
    pytest.importorskip("pybullet")
    with ReplayServer(0, benchmark_python=sys.executable) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(method, path, payload=None):
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=30)
            try:
                body = None if payload is None else json.dumps(payload)
                headers = {} if body is None else {"Content-Type": "application/json"}
                connection.request(method, path, body, headers)
                response = connection.getresponse()
                data = response.read()
                if response.getheader("Content-Type", "").startswith("application/json"):
                    data = json.loads(data)
                return response.status, data
            finally:
                connection.close()

        try:
            yield request
        finally:
            server.shutdown()
            thread.join()


def _settled(request, path):
    deadline = monotonic() + 20
    while monotonic() < deadline:
        code, status = request("GET", path)
        assert code == 200
        if status["state"] not in {"starting", "busy"}:
            return status
        sleep(0.02)
    pytest.fail(f"Simulation remained in {status['state']}: {status}")


@pytest.mark.parametrize(
    ("profile", "task", "options", "dimension"),
    [
        ("playground.franka", "free_play", {"seed": 2}, 14),
        ("playground.franka", "block_transfer", {"direction": "right_to_left"}, 14),
        ("playground.franka", "composition", {"task_id": "train_pair_00", "replica_index": 49}, 18),
        ("playground.flexiv", "free_play", {}, 20),
        ("playground.flexiv", "t08", {}, 20),
    ],
)
def test_shared_pybullet_lifecycle(dashboard, profile, task, options, dimension):
    prefix = "/api/live/sessions"
    code, data = dashboard("POST", prefix, {"profile": profile, "taskId": task, "options": options})
    assert code == 202, data
    path = f"{prefix}/{data['id']}"
    try:
        ready = _settled(dashboard, path)
        assert ready["state"] == "ready", ready
        assert ready["actionSpec"]["shape"] == [dimension]
        assert ready["episode"]["controlStep"] == 0
        assert ready["task"]["taskId"] == task
        if task == "block_transfer":
            assert "右侧源区" in ready["task"]["instruction"]
        assert dashboard("GET", f"{path}/frame.jpg")[1].startswith(b"\xff\xd8")

        camera = next(camera for camera in ready["cameras"] if camera != ready["camera"])
        assert dashboard("POST", f"{path}/command", {"action": "camera", "camera": camera})[0] == 202
        viewed = _settled(dashboard, path)
        assert viewed["camera"] == camera
        assert viewed["frameVersion"] > ready["frameVersion"]
        assert viewed["episode"]["controlStep"] == 0

        binding = {"controlToken": viewed["controlToken"], "expectedStep": viewed["step"]}
        values = viewed["holdAction"]
        assert len(values) == dimension
        assert (
            dashboard(
                "POST", f"{path}/command", {**binding, "action": "native", "values": [False] * dimension}
            )[0]
            == 400
        )
        assert (
            dashboard("POST", f"{path}/command", {**binding, "action": "native", "values": values})[0] == 202
        )
        stepped = _settled(dashboard, path)
        assert stepped["episode"]["controlStep"] == 1

        assert stepped["diagnostics"]["stateMs"] <= stepped["diagnostics"]["frameMs"]
        assert (
            dashboard(
                "POST", f"{path}/command", {"action": "reset", "controlToken": stepped["controlToken"]}
            )[0]
            == 202
        )
        reset = _settled(dashboard, path)
        assert reset["state"] == "ready"
        assert reset["controlToken"] != stepped["controlToken"]
        assert (
            dashboard("POST", f"{path}/command", {**binding, "action": "native", "values": values})[0] == 409
        )
        assert _settled(dashboard, path)["step"] == 0
        assert reset["episode"]["controlStep"] == 0
        assert reset["task"].get("seed") == ready["task"].get("seed")
    finally:
        assert dashboard("DELETE", path)[0] == 204
