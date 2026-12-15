import http.client
import json
import os
import shlex
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch
from urllib.parse import urlencode

from tools.replay_server import ReplayServer
from tools.replay_sim import LiveError


class FakeLiveManager:
    def __init__(self):
        self.session = None
        self.command_payload = None
        self.control_mode = None
        self.task_id = None
        self.options = None

    def profiles(self):
        return [{"id": "tabletop", "label": "Franka tabletop", "base": False, "ee": True}]

    def create(self, profile, *, control_mode="joint", task_id=None, options=None):
        if profile not in {"tabletop", "benchmark.libero_pro"}:
            raise LiveError(400, "Unknown simulation profile.")
        self.control_mode = control_mode
        self.task_id = task_id
        self.options = options
        self.session = {"id": "sample", "state": "starting", "frameVersion": 0, "error": None}
        return self.session

    def status(self, session_id):
        if self.session is None or session_id != self.session["id"]:
            raise LiveError(404, "Live simulation session not found.")
        return self.session

    def command(self, session_id, payload):
        session = self.status(session_id)
        self.command_payload = payload
        session.update(state="ready", frameVersion=1)
        return session

    def current(self):
        return self.session

    def frame(self, session_id):
        return b"jpeg data" if self.status(session_id)["frameVersion"] else None

    def delete(self, session_id):
        self.status(session_id)
        self.session = None

    def close(self):
        self.session = None


class ReplayServerTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "web").mkdir()
        (self.root / "web" / "index.html").write_text("<title>Replay</title>")
        self.outputs = self.root / "outputs"
        self.manager = FakeLiveManager()
        self.start_server(manager=self.manager)

    def start_server(self, **options):
        self.server = ReplayServer(0, repository=self.root, **options)
        worker = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, method, target, *, headers=None, payload=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        headers = dict(headers or {})
        body = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers.setdefault("Content-Type", "application/json")
        try:
            connection.request(method, target, body=body, headers=headers)
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def test_listing_is_fresh_and_includes_direct_children(self):
        status, headers, body = self.request("GET", "/api/outputs")
        self.assertEqual((status, json.loads(body)), (200, {"entries": []}))
        self.assertEqual(headers["Cache-Control"], "no-store")

        folder = self.outputs / "run #1"
        folder.mkdir(parents=True)
        (folder / "café.MP4").write_bytes(b"movie")
        (self.outputs / "notes.txt").write_text("notes")
        status, _, body = self.request("GET", "/api/outputs?path=")
        self.assertEqual(status, 200)
        self.assertEqual(
            json.loads(body),
            {
                "entries": [
                    {"name": "run #1", "kind": "directory", "path": "run #1"},
                    {"name": "notes.txt", "kind": "file", "path": "notes.txt"},
                ]
            },
        )
        status, _, body = self.request("GET", "/api/outputs?" + urlencode({"path": folder.name}))
        self.assertEqual(status, 200)
        self.assertEqual(
            json.loads(body),
            {
                "entries": [
                    {"name": "café.MP4", "kind": "file", "path": "run #1/café.MP4"},
                ]
            },
        )
        self.assertEqual(self.request("GET", "/api/outputs?path=missing")[0], 404)

    def test_saved_take_plays_without_actions_or_verification(self):
        take_id = "a" * 32
        root = self.server.recording_root / take_id
        root.mkdir(parents=True)
        manifest = {
            "schema": "alpha_gym.interactive_take.v1",
            "id": take_id,
            "identity": {},
            "state": "saved",
            "steps": 1,
            "createdAt": "2026-12-13T00:00:00Z",
        }
        (root / "manifest.json").write_text(json.dumps(manifest))
        frame = {"step": 1, "camera": "rgb", "path": "frames/00000001.jpg"}
        (root / "frames.jsonl").write_text(json.dumps(frame) + "\n")
        target = f"/api/recordings/takes/{take_id}"
        status, _, body = self.request("GET", target)
        self.assertEqual(status, 200)
        saved = json.loads(body)
        self.assertEqual(saved["frames"][0]["step"], 1)
        self.assertNotIn("series", saved)
        self.assertNotIn("timeline", saved)
        self.assertEqual(self.request("POST", target + "/verify", payload={})[0], 404)
        self.assertEqual(self.request("GET", target + "/episode.npz")[0], 404)

    def test_mp4_head_and_seek_ranges(self):
        self.outputs.mkdir()
        (self.outputs / "clip.MP4").write_bytes(b"0123456789")
        target = "/api/recording?path=clip.MP4"
        status, headers, body = self.request("GET", target)
        self.assertEqual((status, headers["Content-Type"], body), (200, "video/mp4", b"0123456789"))
        status, headers, body = self.request("HEAD", target, headers={"Range": "bytes=0-2"})
        self.assertEqual(
            (status, headers["Content-Length"], headers["Accept-Ranges"], body),
            (200, "10", "bytes", b""),
        )
        for range_header, content_range, expected in (
            ("bytes=0-1", "bytes 0-1/10", b"01"),
            ("bytes=7-30", "bytes 7-9/10", b"789"),
            ("bytes=7-", "bytes 7-9/10", b"789"),
            ("bytes=-2", "bytes 8-9/10", b"89"),
        ):
            with self.subTest(range=range_header):
                status, headers, body = self.request("GET", target, headers={"Range": range_header})
                self.assertEqual((status, headers["Content-Range"], body), (206, content_range, expected))
                self.assertEqual(int(headers["Content-Length"]), len(expected))
        status, headers, body = self.request("GET", target, headers={"Range": "bytes=10-"})
        self.assertEqual((status, headers["Content-Range"], body), (416, "bytes */10", b""))

    def test_dashboard_assets_are_bound_to_the_running_server(self):
        status, _, body = self.request("GET", "/api/dashboard")
        self.assertEqual(status, 200)
        build = json.loads(body)
        self.assertEqual(build["apiVersion"], 2)
        (self.root / "web" / "index.html").write_text("<title>Different build</title>")
        self.assertEqual(self.request("GET", "/")[2], b"<title>Replay</title>")
        self.assertEqual(json.loads(self.request("GET", "/api/dashboard")[2])["build"], build["build"])

    def test_static_and_recording_access_stay_inside_roots(self):
        self.outputs.mkdir()
        outside = self.root / "outside.mp4"
        outside.write_bytes(b"outside")
        (self.outputs / "alias.mp4").symlink_to(outside)
        (self.outputs / "alias").symlink_to(self.root, target_is_directory=True)
        (self.outputs / "notes.txt").write_text("notes")
        (self.root / "web" / "simulator.js").symlink_to(outside)

        self.assertEqual(self.request("GET", "/")[2], b"<title>Replay</title>")
        for route in (
            "/simulator.js",
            "/outside.mp4",
            "/api/recording?path=notes.txt",
            "/api/recording?path=alias.mp4",
            "/api/recording?path=alias/outside.mp4",
        ):
            self.assertEqual(self.request("GET", route)[0], 404)
        self.assertEqual(self.request("GET", "/api/recording?path=..%2Foutside.mp4")[0], 400)
        self.assertEqual(self.request("GET", "/api/recording?path=%2Foutside.mp4")[0], 400)
        self.assertEqual(self.request("GET", "/", headers={"Host": "elsewhere.invalid"})[0], 403)
        self.assertEqual(
            json.loads(self.request("GET", "/api/outputs")[2]),
            {
                "entries": [
                    {"name": "notes.txt", "kind": "file", "path": "notes.txt"},
                ]
            },
        )

    def test_live_routes_and_same_origin_writes(self):
        sessions = "/api/live/sessions"
        session = sessions + "/sample"
        self.assertEqual(self.request("GET", "/api/live/session")[0], 204)
        status, _, body = self.request("GET", "/api/live/profiles")
        self.assertEqual((status, json.loads(body)), (200, {"profiles": self.manager.profiles()}))
        self.assertEqual(
            self.request(
                "POST",
                sessions,
                payload={"profile": "tabletop"},
                headers={
                    "Origin": "http://elsewhere.invalid",
                },
            )[0],
            403,
        )
        self.assertEqual(
            self.request(
                "POST",
                sessions,
                payload={"profile": "tabletop"},
                headers={
                    "Content-Type": "text/plain",
                },
            )[0],
            415,
        )
        live_origin = {"Origin": f"http://127.0.0.1:{self.server.server_port}"}
        status, _, body = self.request("POST", sessions, payload={"profile": "tabletop"}, headers=live_origin)
        self.assertEqual((status, json.loads(body)["state"]), (202, "starting"))
        self.assertEqual(self.manager.control_mode, "joint")
        self.assertEqual(self.request("GET", session)[0], 200)
        self.assertEqual(self.request("GET", session + "/frame.jpg")[0], 404)
        self.assertEqual(self.request("POST", session + "/command", payload={"type": "reset"})[0], 400)
        command = {"action": "joint", "joint": 1, "direction": -1}
        self.assertEqual(self.request("POST", session + "/command", payload=command)[0], 202)
        self.assertEqual(self.manager.command_payload, command)
        status, headers, body = self.request("GET", session + "/frame.jpg?v=1")
        self.assertEqual(
            (status, headers["Content-Type"], headers["Cache-Control"], body),
            (200, "image/jpeg", "no-store", b"jpeg data"),
        )
        self.assertEqual(self.request("DELETE", session, headers=live_origin)[0], 204)
        self.assertEqual(self.request("GET", session)[0], 404)
        invalid = {"profile": "tabletop", "controlMode": "something else"}
        self.assertEqual(self.request("POST", sessions, payload=invalid)[0], 400)
        for invalid_id in (None, "", 42):
            invalid_task = {"profile": "tabletop", "taskId": invalid_id}
            self.assertEqual(self.request("POST", sessions, payload=invalid_task)[0], 400)
        ee = {"profile": "tabletop", "controlMode": "ee", "taskId": "PickCube-v1"}
        self.assertEqual(self.request("POST", sessions, payload=ee)[0], 202)
        self.assertEqual(self.manager.control_mode, "ee")
        self.assertEqual(self.manager.task_id, "PickCube-v1")
        command = {"action": "ee", "axis": "z", "direction": 1}
        self.assertEqual(self.request("POST", session + "/command", payload=command)[0], 202)
        self.assertEqual(self.manager.command_payload, command)

    def test_shared_launch_forwards_case_options(self):
        case = {
            "profile": "benchmark.libero_pro",
            "taskId": "libero_goal_swap/0",
            "options": {"init_mode": "seeded", "seed": 17},
        }
        status, _, body = self.request("POST", "/api/live/sessions", payload=case)
        self.assertEqual((status, json.loads(body)["state"]), (202, "starting"))
        self.assertEqual(self.manager.task_id, case["taskId"])
        self.assertEqual(self.manager.options, case["options"])
        self.assertEqual(self.request("POST", "/api/live/sessions", payload={**case, "options": []})[0], 400)

    def test_missing_custom_interpreter_leaves_replay_available(self):
        self.start_server(sim_python=str(self.root / "missing-simulator-python"))
        status, _, body = self.request("GET", "/api/live/profiles")
        self.assertEqual(status, 200)
        runtime = json.loads(body)["runtime"]
        self.assertIsNone(runtime["python"])
        self.assertIn("missing-simulator-python", runtime["error"])
        self.assertIn("ALPHA_GYM_SIM_PYTHON", runtime["error"])
        status, _, body = self.request("POST", "/api/live/sessions", payload={"profile": "tabletop"})
        self.assertEqual((status, json.loads(body)["error"]), (503, runtime["error"]))
        self.assertEqual(self.request("GET", "/")[2], b"<title>Replay</title>")
        self.assertEqual(self.request("GET", "/api/outputs")[0], 200)

    def test_missing_native_dependencies_leave_recording_playback_available(self):
        executable = self.root / "isolated-python"
        executable.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -S "$@"\n')
        executable.chmod(0o755)
        self.outputs.mkdir()
        (self.outputs / "clip.mp4").write_bytes(b"0123456789")
        with patch.dict(os.environ, clear=True):
            self.start_server(sim_python=str(executable))
            status, _, body = self.request("GET", "/api/live/profiles")
            self.assertEqual(status, 200)
            runtime = json.loads(body)["runtime"]
            self.assertIsNone(runtime["python"])
            self.assertIn("Missing simulator packages", runtime["error"])
            self.assertIn("maniskill-replay", runtime["error"])
            self.assertIn("ALPHA_GYM_SIM_PYTHON", runtime["error"])
            status, _, body = self.request("POST", "/api/live/sessions", payload={"profile": "tabletop"})
            self.assertEqual((status, json.loads(body)["error"]), (503, runtime["error"]))
            self.assertEqual(self.request("GET", "/")[2], b"<title>Replay</title>")
            self.assertEqual(self.request("GET", "/api/outputs")[0], 200)
            status, headers, body = self.request(
                "GET", "/api/recording?path=clip.mp4", headers={"Range": "bytes=2-5"}
            )
            self.assertEqual((status, headers["Content-Range"], body), (206, "bytes 2-5/10", b"2345"))


def test_dashboard_import_requires_only_standard_library():
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import sys; import tools.replay_server; import tools.replay_sim; "
            "assert not {'alpha_gym', 'numpy', 'PIL', 'torch', 'mani_skill', 'sapien'} & sys.modules.keys()",
        ],
        cwd=Path(__file__).resolve().parents[2],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
