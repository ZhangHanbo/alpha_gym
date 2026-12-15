"""Exercise the live manager with a fake agent and a delayed simulator tick."""

import http.client
import json
import os
from multiprocessing import get_context
from queue import Queue
from threading import Thread
from time import monotonic, sleep
from types import SimpleNamespace
from urllib.parse import urlencode

import pytest

from tools import replay_take
from tools.replay_server import ReplayServer
from tools.replay_sim import LiveError, LiveManager

PROFILE = "playground.autolife"
ACTION_SPEC = {"shape": [1], "dtype": "float64", "contract": "fake_joint"}
TRAJECTORY = {"waypoints": [{"ticks": 1, "base": {"forward_m": 0.05}}]}


def _preview_worker(connection, _profile, task_id, config, entered, release):
    replay_take._launch_video = lambda _: None
    camera = "task_topdown"
    view = {"panX": 0, "panY": 0, "zoom": 1}
    take = frame = None

    def send(image=None):
        connection.send(
            (
                "ready",
                image,
                None,
                {"taskId": task_id},
                {
                    "actionSpec": ACTION_SPEC,
                    "recording": take.status() if take else None,
                    "agentSkills": ["run_trajectory"],
                    "cameras": [camera],
                    "camera": camera,
                    "episode": {"controlStep": 0},
                    "preview": take is None,
                    "previewReady": take is None and frame is not None,
                    "viewer": {"mode": "native", "view": view},
                    **({"frameStep": 0, "frameCamera": camera} if image else {}),
                },
            )
        )

    assert config["preview"] and config["initial_take_id"] is None
    with connection:
        send()
        while (command := connection.recv()) is not None:
            action = command["action"]
            if action == "camera_retry":
                frame = b"reset scene"
                send(frame)
            elif action == "camera_view":
                view = {name: command[name] for name in view}
                frame = b"reframed reset scene"
                send(frame)
            elif action == "record_begin":
                entered.set()
                assert release.wait(5)
                take = replay_take.TakeJournal(
                    config["recording_root"],
                    command["takeId"],
                    identity=config["recording_identity"],
                    initial={"qpos": [0.0]},
                    action_spec=ACTION_SPEC,
                )
                take.frame(frame, camera=camera)
                send()
            else:
                raise AssertionError(command)
        if take:
            take.finish("stopped")


def _shared_worker(connection, _profile, task_id, config, entered, release, *, crash, complete):
    replay_take._launch_video = lambda _: None
    take = replay_take.TakeJournal(
        config["recording_root"],
        config["initial_take_id"],
        identity={**config["recording_identity"], "seed": 0},
        initial={"qpos": [0.0]},
        action_spec=ACTION_SPEC,
    )

    def send(state="ready", *, frame=None, **event):
        connection.send(
            (
                state,
                frame,
                None,
                {"taskId": task_id, "success": None},
                {
                    "actionSpec": ACTION_SPEC,
                    "recording": take.status(),
                    "agentSkills": ["run_trajectory"],
                    "cameras": ["overhead"],
                    "episode": {"controlStep": take.status()["steps"], "success": None},
                },
                event,
            )
        )

    def frame():
        take.frame(b"jpeg", camera="overhead")
        return b"jpeg"

    with connection:
        send(frame=frame(), frameStep=0)
        while (command := connection.recv()) is not None:
            action = command["action"]
            if action == "agent_skill":
                assert command["skill"] == "run_trajectory"
                plan = command["arguments"]
                assert plan == TRAJECTORY
                take.trajectory(plan, run_id=command["runId"])
                target = plan["waypoints"][0]["base"]["forward_m"]
                first = take.before_step(
                    {**ACTION_SPEC, "values": [target]},
                    source="agent",
                    run_id=command["runId"],
                )
                entered.set()
                assert release.wait(5)
                if crash:
                    os._exit(23)
                if not complete:
                    assert connection.poll(5)
                    assert connection.recv() == {"action": "cancel_agent", "requestId": command["requestId"]}
                take.after_step(first, after={"qpos": [target]}, outcome={"accepted": True})
                send(
                    frame=frame(),
                    kind="complete",
                    requestId=command["requestId"],
                    frameStep=first,
                    result={
                        "status": "completed" if complete else "cancelled",
                        "steps": 1,
                        "measured": {"qpos": [target]},
                    },
                )
            elif action == "agent_observe":
                send(
                    kind="complete",
                    requestId=command["requestId"],
                    result={"controlStep": take.status()["steps"]},
                )
            elif action == "camera":
                send(frame=frame(), frameStep=take.status()["steps"])
            elif action == "native":
                step = take.before_step({**ACTION_SPEC, "values": command["values"]}, source="native")
                take.after_step(step, after={"qpos": command["values"]}, outcome={"accepted": True})
                send(frame=frame(), frameStep=step)
            elif action == "record_save":
                take.finish(command["reason"])
                send()
            else:
                raise AssertionError(command)
        take.finish("stop")


@pytest.fixture
def live(tmp_path):
    context = get_context("spawn")
    root = tmp_path / "outputs" / "interactive"
    entered, release = context.Event(), context.Event()
    runs, results = Queue(), Queue()
    manager = None

    def start(*, crash=False, complete=False, idle_timeout=30):
        nonlocal manager
        runtime = SimpleNamespace(
            profiles=lambda: [{"id": PROFILE}],
            validate=lambda *_: {"options": {"endpoint": "private-endpoint", "archive_sha256": "proof"}},
            launch=lambda _, args: context.Process(
                target=_shared_worker,
                args=(*args, entered, release),
                kwargs={"crash": crash, "complete": complete},
            ),
        )

        def runner(session_id, run):
            runs.put(run)
            if run.previous_goal is not None:
                observation = _tool(manager, session_id, run, "observe")
                _tool(
                    manager, session_id, run, "finish", message="Reached the updated target.", completed=True
                )
                results.put(observation)
            else:
                try:
                    if complete:
                        try:
                            _tool(manager, session_id, run, "run_trajectory", **TRAJECTORY)
                        except LiveError as error:
                            results.put(error)
                    _tool(manager, session_id, run, "observe")
                    result = _tool(manager, session_id, run, "run_trajectory", **TRAJECTORY)
                    if complete:
                        try:
                            _tool(manager, session_id, run, "run_trajectory", **TRAJECTORY)
                        except LiveError as error:
                            results.put(error)
                        _tool(
                            manager, session_id, run, "finish", message="Executed the plan.", completed=True
                        )
                    results.put(result)
                except LiveError as error:
                    results.put(error)
            return None, None

        manager = LiveManager(
            env_runtime=runtime,
            recording_root=root,
            agent_runner=runner,
            idle_timeout=idle_timeout,
        )
        session_id = manager.create(PROFILE, task_id="free_play", record=True)["id"]
        take_id = _wait(manager, session_id, lambda status: status["state"] == "ready")["recording"]["id"]
        return manager, session_id, take_id

    try:
        yield SimpleNamespace(
            start=start,
            root=root,
            entered=entered,
            release=release,
            runs=runs,
            results=results,
        )
    finally:
        release.set()
        if manager is not None:
            manager.close()


def _wait(manager, session_id, predicate):
    deadline = monotonic() + 5
    status = manager.status(session_id)
    while not predicate(status) and monotonic() < deadline:
        sleep(0.01)
        status = manager.status(session_id)
    assert predicate(status), status
    return status


def _tool(manager, session_id, run, name, **arguments):
    return manager.agent_api(
        session_id,
        "Bearer " + run.token,
        {"action": "tool", "name": name, "arguments": arguments},
    )


def _instruct(manager, session_id, instruction):
    current = manager.status(session_id)
    manager.command(
        session_id,
        {"action": "agent_instruction", "instruction": instruction, "controlToken": current["controlToken"]},
    )


def _http(server, method, path, payload=None, **headers):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        body = None if payload is None else json.dumps(payload)
        if body is not None:
            headers["Content-Type"] = "application/json"
        connection.request(method, path, body, headers)
        response = connection.getresponse()
        content_type = response.getheader("Content-Type", "")
        data = response.read()
        return (
            response.status,
            content_type,
            json.loads(data) if content_type.startswith("application/json") else data,
        )
    finally:
        connection.close()


def test_current_session_reattaches_while_agent_runs_without_browser_polling(live):
    idle_timeout = 0.3
    manager, session_id, take_id = live.start(complete=True, idle_timeout=idle_timeout)
    _instruct(manager, session_id, "Advance one step")
    assert live.entered.wait(5)
    sleep(2 * idle_timeout)
    attached = manager.current()
    assert attached["id"] == session_id
    assert (attached["profile"], attached["taskId"]) == (PROFILE, "free_play")
    assert attached["workspace"] == "record"
    assert attached["recording"]["id"] == take_id
    assert attached["state"] == "busy" and attached["agent"]["owner"] == "agent"
    assert attached["frameAgeSeconds"] >= idle_timeout
    live.release.set()
    assert live.results.get(timeout=5).status == 409  # A run requires observe before motion.
    assert live.results.get(timeout=5).status == 409  # Each run can submit only one trajectory.
    assert live.results.get(timeout=5)["status"] == "completed"


@pytest.mark.parametrize("instruction", [None, "Move forward 5 cm."])
def test_preview_requires_current_frame_and_promotes_before_launch(tmp_path, instruction):
    context = get_context("spawn")
    entered, release = context.Event(), context.Event()
    root = tmp_path / "outputs" / "interactive"
    runtime = SimpleNamespace(
        profiles=lambda: [{"id": PROFILE}],
        validate=lambda *_: {"options": {}},
        launch=lambda _, args: context.Process(target=_preview_worker, args=(*args, entered, release)),
    )
    runs = Queue()

    def runner(_, run):
        runs.put(run.instruction)
        return "Instruction received.", None

    with ReplayServer(
        0,
        repository=tmp_path,
        manager=LiveManager(env_runtime=runtime, recording_root=root, agent_runner=runner),
    ) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            prefix = "/api/live/sessions"
            launch = {"profile": PROFILE, "taskId": "free_play", "preview": True}
            assert _http(server, "POST", prefix, {**launch, "record": True})[0] == 400
            assert _http(server, "POST", prefix, {"profile": "tabletop", "preview": True})[0] == 400
            _, _, started = _http(server, "POST", prefix, launch)
            session = f"{prefix}/{started['id']}"

            def command(action, **fields):
                return _http(server, "POST", session + "/command", {"action": action, **fields})

            initial = _wait(server.live, started["id"], lambda status: status["state"] == "ready")
            assert initial["preview"] and not initial["previewReady"]
            assert command("record_begin", frameVersion=1)[0] == 409
            assert command("native", values=[1])[0] == 409
            assert command("record_start")[0] == 409
            assert command("camera_view", panX=2, panY=0, zoom=1)[0] == 400
            assert command("camera_retry")[0] == 202
            _wait(server.live, started["id"], lambda status: status["previewReady"])
            assert _http(server, "GET", session + "/frame.jpg?version=1")[2] == b"reset scene"

            assert command("camera_view", panX=0.25, panY=0.5, zoom=2)[0] == 202
            viewed = _wait(server.live, started["id"], lambda status: status["frameVersion"] == 2)
            assert viewed["episode"]["controlStep"] == 0
            assert viewed["recording"] is None
            assert _http(server, "GET", session + "/frame.jpg?version=1")[0] == 409
            current_frame = _http(server, "GET", session + "/frame.jpg?version=2")[2]
            assert current_frame == b"reframed reset scene"
            assert command("record_begin", frameVersion=1)[0] == 409
            assert replay_take.list_takes(root) == []

            arguments = {"instruction": instruction} if instruction else {}
            assert command("record_begin", frameVersion=2, **arguments)[0] == 202
            assert entered.wait(5)
            assert runs.empty()
            assert replay_take.list_takes(root) == []
            release.set()

            recording = _wait(server.live, started["id"], lambda status: not status["preview"])
            take_id = recording["recording"]["id"]
            take = replay_take.load_take(root, take_id, active_ids={take_id})
            assert recording["episode"]["controlStep"] == take["frames"][0]["step"] == 0
            artifact = urlencode({"path": take["frames"][0]["path"]})
            assert _http(server, "GET", "/api/recording?" + artifact)[2] == current_frame
            if instruction:
                assert runs.get(timeout=5) == instruction
            else:
                assert runs.empty()
                assert recording["agent"]["owner"] == "manual"
            assert command("record_begin", frameVersion=2)[0] == 409
        finally:
            release.set()
            server.shutdown()
            thread.join(timeout=5)


def test_takeover_waits_for_in_flight_tick_and_keeps_manual_correction(live):
    manager, session_id, take_id = live.start()
    _instruct(manager, session_id, "Drive forward five centimeters.")
    run = live.runs.get(timeout=5)
    assert live.entered.wait(5)
    token = manager.status(session_id)["controlToken"]
    assert (
        manager.command(session_id, {"action": "agent_takeover", "controlToken": token})["agent"]["state"]
        == "pausing"
    )
    with pytest.raises(LiveError) as stale:
        _tool(manager, session_id, run, "observe")
    assert stale.value.status == 403
    native = {
        "action": "native",
        "values": [0.03125],
        "controlToken": manager.status(session_id)["controlToken"],
        "expectedStep": 0,
    }
    with pytest.raises(LiveError) as in_flight:
        manager.command(session_id, native)
    assert in_flight.value.status == 409
    assert live.results.get(timeout=5).status == 409
    live.release.set()
    ready = _wait(manager, session_id, lambda status: status["agent"]["owner"] == "manual")
    assert ready["recording"]["steps"] == 1
    manager.command(session_id, {"action": "camera", "camera": "overhead"})
    viewed = _wait(manager, session_id, lambda status: status["state"] == "ready")
    assert viewed["frameStep"] == viewed["recording"]["steps"] == 1
    with pytest.raises(LiveError, match="advanced"):
        manager.command(session_id, native)
    native.update(controlToken=viewed["controlToken"], expectedStep=viewed["step"])
    manager.command(session_id, native)
    _wait(manager, session_id, lambda status: status["recording"]["steps"] == 2)
    manager.command(session_id, {"action": "record_save", "controlToken": viewed["controlToken"]})
    _wait(manager, session_id, lambda status: status["recording"]["state"] == "saved")
    assert take_id not in manager.active_take_ids()
    native["expectedStep"] = 2
    with pytest.raises(LiveError, match="Control changed"):
        manager.command(session_id, native)
    native["controlToken"] = manager.status(session_id)["controlToken"]
    with pytest.raises(LiveError, match="Start a take"):
        manager.command(session_id, native)
    assert manager.status(session_id)["step"] == 2

    detail = replay_take.load_take(live.root, take_id)
    assert [row["source"] for row in detail["timeline"]] == ["agent", "native"]
    assert [row["step"] for row in detail["frames"]] == [0, 1, 1, 2]
    assert [row["type"] for row in detail["events"]] == ["instruction", "handoff"]
    rows = [json.loads(line) for line in (live.root / take_id / "steps.jsonl").read_text().splitlines()]
    assert [row["action"]["values"] for row in rows if row["kind"] == "intent"] == [[0.05], [0.03125]]
    assert "endpoint" not in detail["identity"]["options"]


def test_correction_starts_after_drain_with_latest_state(live):
    manager, session_id, take_id = live.start()
    _instruct(manager, session_id, "Drive forward.")
    first_run = live.runs.get(timeout=5)
    assert live.entered.wait(5)
    _instruct(manager, session_id, "Hold position here.")
    assert live.runs.empty()
    assert live.results.get(timeout=5).status == 409
    live.release.set()
    correction = live.runs.get(timeout=5)
    assert (correction.previous_goal, correction.instruction) == (
        first_run.instruction,
        "Hold position here.",
    )
    assert correction.id != first_run.id
    assert live.results.get(timeout=5) == {"controlStep": 1}
    status = manager.status(session_id)
    assert status["agent"]["state"] == "complete"
    assert status["episode"]["success"] is None
    detail = replay_take.load_take(live.root, take_id, active_ids=manager.active_take_ids())
    assert detail["state"] == "recording"
    assert [event["type"] for event in detail["events"]] == ["instruction", "instruction", "agent_result"]
    assert detail["events"][-1]["completed"] is True


def test_worker_exit_preserves_unknown_agent_step(live):
    manager, session_id, take_id = live.start(crash=True)
    _instruct(manager, session_id, "Drive forward.")
    run = live.runs.get(timeout=5)
    assert live.entered.wait(5)
    live.release.set()
    assert live.results.get(timeout=5).status == 409
    _wait(manager, session_id, lambda status: status["state"] == "error")

    detail = replay_take.load_take(live.root, take_id, active_ids=manager.active_take_ids())
    assert (detail["state"], detail["steps"], detail["reason"]) == ("partial", 0, "interrupted")
    unknown = detail["timeline"][0]
    assert (unknown["runId"], unknown["status"]) == (run.id, "uncertain")
    assert [row["step"] for row in detail["frames"]] == [0]


def test_agent_observes_before_submitting_one_trajectory(live):
    manager, session_id, take_id = live.start(complete=True)
    _instruct(manager, session_id, "Drive forward.")
    run = live.runs.get(timeout=5)
    assert live.results.get(timeout=5).status == 409
    assert live.entered.wait(5)
    live.release.set()
    assert live.results.get(timeout=5).status == 409
    assert live.results.get(timeout=5)["status"] == "completed"
    detail = replay_take.load_take(live.root, take_id, active_ids=manager.active_take_ids())
    assert [(row["step"], row["runId"]) for row in detail["timeline"]] == [(1, run.id)]
    rows = [json.loads(line) for line in (live.root / take_id / "steps.jsonl").read_text().splitlines()]
    plans = [row for row in rows if row["kind"] == "trajectory"]
    assert len(plans) == 1 and plans[0]["runId"] == run.id
    assert plans[0]["step"] == 0 and plans[0]["waypoints"] == TRAJECTORY["waypoints"]
    assert rows[1]["kind"] == "trajectory"


def test_agent_authorization_and_saved_take_routes(live):
    manager, session_id, take_id = live.start()
    with ReplayServer(0, repository=live.root.parents[1], manager=manager) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            session = f"/api/live/sessions/{session_id}"

            def command(action, **fields):
                token = manager.status(session_id)["controlToken"]
                return _http(
                    server, "POST", f"{session}/command", {"controlToken": token, "action": action, **fields}
                )[0]

            takes = "/api/recordings/takes"
            assert _http(server, "GET", takes)[2]["takes"][0]["state"] == "recording"
            assert command("agent_instruction", instruction="Drive forward.") == 202
            run = live.runs.get(timeout=5)
            assert live.entered.wait(5)
            endpoint = f"{session}/agent"
            assert _http(server, "POST", endpoint, {"action": "list"})[0] == 403
            assert (
                _http(server, "POST", endpoint, {"action": "list"}, Authorization="Bearer invalid")[0] == 403
            )
            auth = {"Authorization": "Bearer " + run.token}
            assert (
                _http(
                    server,
                    "POST",
                    endpoint,
                    {"action": "list"},
                    **auth,
                    Origin=f"http://127.0.0.1:{server.server_port}",
                )[0]
                == 403
            )
            status, _, response = _http(server, "POST", endpoint, {"action": "list"}, **auth)
            assert status == 200
            assert [tool["name"] for tool in response["tools"]] == ["observe", "run_trajectory", "finish"]
            assert command("agent_pause") == 202
            assert live.results.get(timeout=5).status == 409
            live.release.set()
            _wait(manager, session_id, lambda status: status["state"] == "ready")
            assert command("record_save") == 202
            _wait(manager, session_id, lambda status: status["recording"]["state"] == "saved")
            status, _, take = _http(server, "GET", f"{takes}/{take_id}")
            assert status == 200 and take["state"] == "saved"
            frame_path = urlencode({"path": take["frames"][0]["path"]})
            assert _http(server, "GET", f"/api/recording?{frame_path}") == (200, "image/jpeg", b"jpeg")
            trajectory = urlencode({"path": take["trajectoryPath"]})
            status, mime, body = _http(server, "GET", f"/api/recording?{trajectory}")
            assert (status, mime) == (200, "application/x-ndjson")
            rows = [json.loads(line) for line in body.splitlines()]
            assert next(row for row in rows if row["kind"] == "intent")["action"]["values"] == [0.05]
        finally:
            live.release.set()
            server.shutdown()
            thread.join()
