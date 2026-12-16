"""Exercise the live controls and saved take in a real browser with API fixtures."""

import os
from base64 import b64decode
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

REQUIRE_BROWSER = os.environ.get("ALPHA_GYM_REQUIRE_BROWSER") == "1"
if REQUIRE_BROWSER:
    from playwright import sync_api as playwright
else:
    playwright = pytest.importorskip("playwright.sync_api")
WEB_ROOT = Path(__file__).resolve().parents[2] / "web"
PIXEL = b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jB7QAAAAASUVORK5CYII="
)
PROFILE = {
    "id": "playground.autolife",
    "label": "Autolife playground",
    "robot": {"id": "autolife", "label": "Autolife"},
    "shared": True,
    "category": "playground",
    "tasks": [{"id": "free_play", "label": "Free play", "agent": {"available": True}}],
}
MANUAL_PROFILE = {
    "id": "playground.flexiv",
    "label": "Flexiv playground",
    "robot": {"id": "flexiv", "label": "Dual Flexiv"},
    "shared": True,
    "category": "playground",
    "tasks": [{"id": "free_play", "label": "Free play"}],
}
EXISTING_PROFILE = {
    "id": "tabletop",
    "label": "Franka tabletop",
    "robot": {"id": "panda", "label": "Franka Panda"},
    "ee": True,
    "joint": True,
    "tasks": [{"id": "PickCube-v1", "label": "Pick and place the cube"}],
}
TAKE = {
    "id": "demo",
    "identity": {"envId": "playground.autolife", "taskId": "free_play"},
    "state": "saved",
    "steps": 3,
}


@pytest.fixture
def browser():
    with playwright.sync_playwright() as runtime:
        try:
            instance = runtime.chromium.launch()
        except playwright.Error as error:
            if REQUIRE_BROWSER or "Executable doesn't exist" not in str(error):
                raise
            pytest.skip("Install Playwright Chromium to run the browser test.")
        yield instance
        instance.close()


def _serve_page(route):
    path = urlsplit(route.request.url).path
    if path == "/":
        route.fulfill(path=WEB_ROOT / "index.html")
    elif path.endswith(".js") and (WEB_ROOT / path[1:]).is_file():
        route.fulfill(path=WEB_ROOT / path[1:], content_type="text/javascript")
    elif path.startswith("/styles/") and path.endswith(".css"):
        route.fulfill(path=WEB_ROOT / path[1:], content_type="text/css")
    elif path == "/api/dashboard":
        route.fulfill(json={"apiVersion": 2, "build": "test", "runtime": {}})
    elif path == "/api/outputs":
        route.fulfill(json={"entries": []})
    else:
        return False
    return True


def test_agent_takeover_and_saved_camera_playback(browser):
    commands = []
    errors = []
    frame_versions = []
    hold_camera_render = False
    pending_view = None
    active = False
    state = {
        "id": "session",
        "profile": PROFILE["id"],
        "taskId": "free_play",
        "recordingAvailable": True,
        "state": "ready",
        "recordingReady": True,
        "step": 0,
        "episodeId": "demo-0",
        "controlToken": "alpha",
        "frameVersion": 1,
        "frameStep": 0,
        "camera": "topdown",
        "cameras": ["topdown", "wrist"],
        "viewer": {"mode": "native", "view": {"panX": 0, "panY": 0, "zoom": 1}},
        "controls": {"mode": "joint", "base": True, "arms": []},
        "episode": {"controlStep": 0, "terminated": False, "truncated": False},
        "recording": None,
        "agentSkills": ["run_trajectory"],
        "agent": {"state": "idle", "owner": "manual", "available": True},
    }
    detail = {
        **TAKE,
        "markers": [{"step": 1, "source": "agent"}, {"step": 3, "source": "keyboard"}],
        "frames": [
            {
                "step": step,
                "camera": camera,
                "timestamp": step / 2,
                "path": f"interactive/demo/frames/{step}.jpg",
            }
            for step, camera in [(0, "front"), (2, "front"), (3, "wrist")]
        ],
    }

    def command(body):
        nonlocal pending_view
        commands.append(body)
        action = body["action"]
        if action == "camera_retry":
            state["frameVersion"] += 1
        elif action == "camera_view":
            view = {axis: body[axis] for axis in ("panX", "panY", "zoom")}
            if hold_camera_render:
                pending_view = view
                state["state"] = "busy"
            else:
                state["viewer"]["view"] = view
                state["frameVersion"] += 1
        elif action == "reset":
            state.update(recordingReady=True, recording=None, frameStep=0, step=0, episodeId="demo-reset")
            state["frameVersion"] += 1
        elif action == "record_begin":
            assert body["frameVersion"] == state["frameVersion"]
            state.update(
                recordingReady=False,
                recording={"id": "demo", "state": "recording", "steps": 0},
            )
        if action == "agent_instruction" or (action == "record_begin" and "instruction" in body):
            state["state"] = "busy"
            state["agent"].update(
                state="running",
                owner="agent",
                instruction=body["instruction"],
                operation="run_trajectory",
                result={
                    "observation": {"proprioception": {"base_pose_wxyz": [0, 0, 0], "qpos": [0.02, 0, 0]}}
                },
            )
        elif action == "agent_pause":
            state["agent"]["state"] = "paused"
            state["state"] = "ready"
        elif action == "agent_resume":
            state["agent"]["state"] = "running"
            state["state"] = "busy"
        elif action == "agent_takeover":
            state["agent"]["state"] = "pausing"
        elif action == "move":
            state["episode"]["controlStep"] = state["step"] = 3
        elif action == "record_save":
            state.update(recording=None, lastRecording=TAKE)
        return state

    def dispatch(route):
        nonlocal active, pending_view
        url = urlsplit(route.request.url)
        path = url.path
        method = route.request.method
        if _serve_page(route):
            return
        if path == "/api/live/profiles":
            route.fulfill(json={"profiles": [PROFILE, MANUAL_PROFILE, EXISTING_PROFILE]})
        elif path == "/api/live/session":
            if active:
                route.fulfill(json=state)
            else:
                route.fulfill(status=204)
        elif path == "/api/live/sessions" and method == "POST":
            body = route.request.post_data_json
            commands.append(body)
            active = True
            if body["profile"] == MANUAL_PROFILE["id"]:
                state.update(
                    profile=MANUAL_PROFILE["id"],
                    state="ready",
                    recordingReady=True,
                    step=0,
                    lastRecording=None,
                    recording=None,
                    frameStep=0,
                    agentSkills=[],
                    agent=None,
                    viewer={"mode": "fixed", "view": {"panX": 0, "panY": 0, "zoom": 1}},
                )
                state["frameVersion"] += 1
            route.fulfill(json=state)
        elif path == "/api/live/sessions/session/command":
            route.fulfill(json=command(route.request.post_data_json))
        elif path == "/api/live/sessions/session":
            if method == "DELETE":
                active = False
                route.fulfill(status=204)
            else:
                if pending_view and not hold_camera_render:
                    state["viewer"]["view"] = pending_view
                    state["frameVersion"] += 1
                    state["state"] = "ready"
                    pending_view = None
                if (state["agent"] or {}).get("state") == "pausing":
                    state["agent"].update(state="paused", owner="manual")
                    state["state"] = "ready"
                route.fulfill(json=state)
        elif path == "/api/recordings/takes":
            saved = bool(state.get("lastRecording"))
            route.fulfill(json={"takes": [TAKE] if saved else []})
        elif path == "/api/recordings/takes/demo":
            route.fulfill(json=detail)
        elif path.endswith("/frame.jpg"):
            version = int(parse_qs(url.query)["version"][0])
            frame_versions.append(version)
            if version == 1:
                route.fulfill(status=409)
            else:
                route.fulfill(body=PIXEL, content_type="image/png")
        elif path == "/api/recording":
            route.fulfill(body=PIXEL, content_type="image/png")
        else:
            route.fulfill(status=404)

    with browser.new_page() as page:
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("**/*", dispatch)
        page.goto("http://127.0.0.1:8001/")
        page.get_by_role("button", name="Simulator", exact=True).click()
        environment = page.locator('#environment-list [aria-pressed="true"]')
        examples = page.get_by_label("ManiSkill example", exact=True)
        view_task = page.get_by_role("button", name="Load task", exact=True)
        start_take = page.get_by_role("button", name="Start recording", exact=True)
        instruction = page.get_by_label("Agent instruction")
        run_instruction = page.get_by_role("button", name="Run instruction")
        playwright.expect(environment).to_have_attribute("data-profile", PROFILE["id"])
        playwright.expect(page.locator(".page-header button")).to_have_text(
            ["Simulator", "Recordings", "Data Engine"]
        )
        playwright.expect(page.locator("#record-tab, #view-task")).to_have_count(0)
        playwright.expect(view_task).to_be_enabled()
        playwright.expect(start_take).to_be_hidden()
        playwright.expect(instruction).to_be_editable()
        examples.select_option(EXISTING_PROFILE["id"])
        playwright.expect(examples).to_have_value(EXISTING_PROFILE["id"])
        playwright.expect(instruction).to_be_hidden()
        page.locator('[data-profile="playground.flexiv"]').click()
        playwright.expect(view_task).to_be_enabled()
        playwright.expect(instruction).to_be_hidden()
        page.locator('[data-profile="playground.autolife"]').click()
        playwright.expect(instruction).to_be_editable()
        instruction.fill("Move forward 5 cm.")
        playwright.expect(run_instruction).to_be_disabled()
        assert not commands

        view_task.click()
        assert "preview" not in commands[0]
        assert "record" not in commands[0]
        assert commands[0]["profile"] == PROFILE["id"]
        playwright.expect(instruction).to_have_value("Move forward 5 cm.")
        playwright.expect(page.locator("#viewer-help")).to_have_text("Top-down camera")
        playwright.expect(run_instruction).to_be_disabled()
        playwright.expect(start_take).to_be_disabled()
        page.get_by_role("button", name="Retry camera").click()
        playwright.expect(run_instruction).to_be_enabled()
        viewport = page.locator("#live-viewport")
        assert not any(entry.get("action") == "move" for entry in commands)
        box = viewport.bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        hold_camera_render = True
        with page.expect_request(
            lambda request: request.method == "POST" and request.post_data_json.get("action") == "camera_view"
        ):
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x + 40, y + 20, steps=3)
            page.mouse.up()
        playwright.expect(run_instruction).to_be_disabled()
        with page.expect_response(
            lambda response: (
                response.request.method == "GET"
                and urlsplit(response.url).path == "/api/live/sessions/session"
            )
        ):
            page.mouse.wheel(0, -60)
            page.mouse.wheel(0, -60)
        assert [entry.get("action") for entry in commands].count("camera_view") == 1
        with page.expect_request(
            lambda request: request.method == "POST" and request.post_data_json.get("action") == "camera_view"
        ):
            hold_camera_render = False
        playwright.expect(run_instruction).to_be_enabled()
        camera_views = [entry for entry in commands if entry.get("action") == "camera_view"]
        assert any(entry["panX"] < 0 and entry["panY"] > 0 for entry in camera_views)
        assert any(entry["zoom"] > 1 for entry in camera_views)
        assert viewport.evaluate("(node) => node.querySelector('img').style.transform") == ""
        page.get_by_role("button", name="Reset view").click()
        playwright.expect(run_instruction).to_be_enabled()
        assert state["viewer"]["view"] == {"panX": 0, "panY": 0, "zoom": 1}

        zoom = page.get_by_role("button", name="Zoom camera in")
        zoom.press("Enter")
        playwright.expect(run_instruction).to_be_enabled()
        assert state["viewer"]["view"]["zoom"] == 1.25

        run_instruction.click()
        record_begin = commands[-1]
        assert record_begin == {
            "action": "record_begin",
            "frameVersion": frame_versions[-1],
            "episodeId": "demo-0",
            "expectedStep": 0,
            "controlToken": "alpha",
            "instruction": "Move forward 5 cm.",
        }
        playwright.expect(page.locator("#agent-status")).to_contain_text("Executing trajectory")
        playwright.expect(page.locator("#agent-result")).to_contain_text("Base x 0.02 m")
        page.locator("#live-viewport").press("w")
        assert [entry.get("action") for entry in commands].count("move") == 0
        page.get_by_label("Agent instruction").fill("Move forward another 2 cm.")
        page.get_by_role("button", name="Send correction").click()
        page.get_by_role("button", name="Pause", exact=True).click()
        playwright.expect(page.get_by_role("button", name="Resume goal")).to_be_enabled()
        page.get_by_role("button", name="Resume goal").click()
        playwright.expect(page.get_by_role("button", name="Pause", exact=True)).to_be_enabled()
        take_over = page.get_by_role("button", name="Take over")
        take_over.click()
        playwright.expect(take_over).to_be_hidden()
        playwright.expect(page.locator("#live-viewport")).to_have_attribute("tabindex", "0")
        with page.expect_request(
            lambda request: request.method == "POST" and request.post_data_json.get("action") == "move"
        ):
            viewport.focus()
            page.keyboard.down("w")
        page.keyboard.up("w")
        page.get_by_role("button", name="Save recording").click()
        page.get_by_role("button", name="View recording").click()
        playwright.expect(page.locator("#take-position")).to_have_text("Initial state")
        page.wait_for_function("document.querySelector('#recorded-frame').naturalWidth > 0")
        position = page.locator("#take-position")
        player = page.locator("#take-playback")
        player.get_by_role("button", name="Play", exact=True).click()
        player.get_by_role("button", name="Pause", exact=True).click()
        playwright.expect(position).to_have_text("Initial state")
        playwright.expect(page.locator("#take-source")).to_be_hidden()
        playwright.expect(page.locator("#take-markers span")).to_have_count(2)
        page.locator("#take-step").press("ArrowRight")
        playwright.expect(page.locator("#take-source")).to_have_text("Agent")
        player.get_by_label("Camera", exact=True).select_option("front")
        page.locator("#take-step").press("End")
        playwright.expect(position).to_have_text("Step 3 of 3 · Camera at step 2")
        playwright.expect(page.locator("#take-source")).to_have_text("Keyboard")
        player.get_by_label("Camera", exact=True).select_option("wrist")
        playwright.expect(position).to_have_text("Step 3 of 3")
        playwright.expect(page.locator("#take-time")).to_have_text("1.5 / 1.5 s")
        playwright.expect(page.locator("#recorded-frame")).to_have_attribute(
            "src", "/api/recording?path=interactive%2Fdemo%2Fframes%2F3.jpg"
        )
        page.locator("#take-list button").click()
        playwright.expect(player.get_by_role("button", name="Pause", exact=True)).to_be_visible()
        playwright.expect(position).to_have_text("Step 3 of 3")
        playwright.expect(player.get_by_label("Camera", exact=True)).to_have_value("")
        page.locator("#take-step").press("Home")
        playwright.expect(position).to_have_text("Initial state")
        first_take_command_count = len(commands)

        page.get_by_role("button", name="Simulator", exact=True).click()
        playwright.expect(page.locator("#live-recording-status")).to_have_text("Saved · 3 steps")
        page.get_by_role("button", name="Stop", exact=True).click()
        page.locator('[data-profile="playground.flexiv"]').click()
        playwright.expect(instruction).to_be_hidden()
        view_task.click()
        playwright.expect(start_take).to_be_enabled()
        playwright.expect(page.locator("#viewer-help")).to_contain_text("Fixed top-down camera")
        box = viewport.bounding_box()
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.mouse.wheel(0, -120)
        page.wait_for_function(
            "new DOMMatrix(getComputedStyle(document.querySelector('#live-frame')).transform).a > 1"
        )
        page.get_by_role("button", name="Reset view").click()
        playwright.expect(start_take).to_be_enabled()
        viewport.scroll_into_view_if_needed()
        box = viewport.bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        touch = page.context.new_cdp_session(page)
        touch.send("Emulation.setTouchEmulationEnabled", {"enabled": True, "maxTouchPoints": 2})

        def contacts(spread):
            return [{"x": x - spread, "y": y, "id": 1}, {"x": x + spread, "y": y, "id": 2}]

        touch.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": contacts(40)})
        touch.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": contacts(80)})
        touch.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        page.wait_for_function(
            "new DOMMatrix(getComputedStyle(document.querySelector('#live-frame')).transform).a > 1"
        )
        touch.send("Emulation.setTouchEmulationEnabled", {"enabled": False})
        page.get_by_role("button", name="Reset view").click()
        start_take.click()
        assert commands[-1] == {
            "action": "record_begin",
            "frameVersion": state["frameVersion"],
            "episodeId": "demo-0",
            "expectedStep": 0,
            "controlToken": "alpha",
        }
        playwright.expect(page.locator("#live-recording-status")).to_have_text("Recording · 0 steps")
        page.get_by_role("button", name="Reset", exact=True).click()
        playwright.expect(start_take).to_be_enabled()
        page.get_by_role("button", name="Stop", exact=True).click()
        playwright.expect(view_task).to_be_enabled()
        playwright.expect(environment).to_have_attribute("data-profile", MANUAL_PROFILE["id"])
        assert [entry.get("action") for entry in commands[first_take_command_count:]] == [
            None,
            "record_begin",
            "reset",
        ]

    actions = [entry.get("action") for entry in commands[1:first_take_command_count]]
    assert [action for action in actions if action != "camera_view"] == [
        "camera_retry",
        "record_begin",
        "agent_instruction",
        "agent_pause",
        "agent_resume",
        "agent_takeover",
        "move",
        "record_save",
    ]
    assert not errors


def test_recording_reconnect_and_navigation_preserve_the_session(browser):
    launches = []
    moves = []
    deletes = []
    errors = []
    fail_poll = False
    hold_recovery = False
    recovery = None
    held_move = None
    state = {
        "id": "existing",
        "profile": MANUAL_PROFILE["id"],
        "taskId": "free_play",
        "recordingAvailable": True,
        "state": "ready",
        "frameVersion": 1,
        "frameStep": 2,
        "frameAgeSeconds": 7,
        "camera": "front",
        "cameras": ["front"],
        "viewer": {"mode": "fixed", "view": {"panX": 0, "panY": 0, "zoom": 1}},
        "controls": {"mode": "joint", "base": True, "arms": []},
        "episode": {"controlStep": 2, "terminated": False, "truncated": False},
        "recording": {"id": "demo", "state": "recording", "steps": 2},
    }

    def dispatch(route):
        nonlocal fail_poll, held_move, recovery
        path = urlsplit(route.request.url).path
        method = route.request.method
        if _serve_page(route):
            return
        if path == "/api/live/session":
            route.fulfill(json=state)
        elif path == "/api/live/profiles":
            route.fulfill(json={"profiles": [PROFILE, MANUAL_PROFILE]})
        elif path == "/api/live/sessions":
            launches.append(route.request.post_data_json)
            route.fulfill(status=409, json={"error": "A session already exists."})
        elif path == "/api/live/sessions/existing" and method == "DELETE":
            deletes.append(path)
            route.fulfill(status=204)
        elif path == "/api/live/sessions/existing":
            if fail_poll:
                fail_poll = False
                route.fulfill(status=503, json={"error": "Temporary status failure."})
            elif hold_recovery:
                recovery = route
            else:
                route.fulfill(json=state)
        elif path == "/api/live/sessions/existing/command":
            moves.append(route.request.post_data_json)
            if held_move is None:
                held_move = route
            else:
                route.fulfill(json=state)
        elif path.endswith("/frame.jpg"):
            route.fulfill(body=PIXEL, content_type="image/png")
        elif path == "/api/recordings/takes":
            route.fulfill(json={"takes": []})
        else:
            route.fulfill(status=404)

    page = browser.new_page()
    page.route("**/*", dispatch)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto("http://frontend-review.invalid/")
    recording_tab = page.get_by_role("button", name="Simulator", exact=True)
    status = page.locator("#simulator-status")
    viewport = page.locator("#live-viewport")
    camera = page.locator("#live-frame")
    playwright.expect(recording_tab).to_have_attribute("aria-pressed", "true")
    playwright.expect(page.locator('#environment-list [aria-pressed="true"]')).to_have_attribute(
        "data-profile", MANUAL_PROFILE["id"]
    )
    playwright.expect(camera).to_be_visible()
    playwright.expect(page.locator("#live-frame-age")).to_have_text("Frame 7 s old")
    playwright.expect(page.locator("#live-recording-status")).to_have_text("Recording · 2 steps")

    viewport.focus()
    with page.expect_request(lambda request: request.url.endswith("/command")):
        page.keyboard.down("w")
    page.keyboard.up("w")
    page.keyboard.press("a")
    assert held_move is not None
    held_move.fulfill(json=state)
    playwright.expect(status).to_have_text("Ready.")
    page.wait_for_timeout(150)
    assert len(moves) == 1
    assert moves[0]["forward"] == 1

    fail_poll = True
    hold_recovery = True
    playwright.expect(status).to_contain_text("Reconnecting", timeout=7000)
    page.wait_for_timeout(500)
    assert recovery is not None
    hold_recovery = False
    recovery.fulfill(json=state)
    playwright.expect(status).to_have_text("Ready.")
    page.get_by_role("button", name="Recordings", exact=True).click()
    playwright.expect(page.locator("#recordings-view")).to_be_visible()
    recording_tab.click()
    playwright.expect(page.locator("#live-recording-status")).to_have_text("Recording · 2 steps")
    playwright.expect(camera).to_be_visible()
    assert not deletes

    state.update(state="ended", episode={**state["episode"], "resetRequired": True})
    page.reload()
    playwright.expect(recording_tab).to_have_attribute("aria-pressed", "true")
    playwright.expect(page.locator("#live-episode-result")).to_contain_text("Reset required")
    playwright.expect(page.get_by_role("button", name="Reset", exact=True)).to_be_enabled()
    assert not errors
    assert not launches
    assert not deletes


def test_control_revision_native_fields_and_remote_recovery(browser):
    """Reject stale edits without retry and keep controls bound to the displayed case."""
    state = {
        "id": "shared",
        "profile": PROFILE["id"],
        "taskId": "free_play",
        "recordingAvailable": True,
        "controlToken": "take-1",
        "state": "ready",
        "frameVersion": 1,
        "frameStep": 2,
        "step": 2,
        "camera": "front",
        "cameras": ["front"],
        "viewer": {"mode": "fixed"},
        "controls": {"mode": "joint", "base": True, "arms": []},
        "episode": {"controlStep": 2},
        "recording": {"id": "take-1", "state": "recording", "steps": 2},
        "actionSpec": {
            "contract": "absolute",
            "shape": [2],
            "components": ["Shoulder", "Finger"],
            "units": ["rad", "m"],
            "low": [-1, 0],
            "high": [1, 0.05],
        },
        "holdAction": [0.1, 0.02],
        "diagnostics": {"stateMs": 120, "frameMs": 230},
    }
    commands = []
    release_calls = []

    def dispatch(route):
        path = urlsplit(route.request.url).path
        if _serve_page(route):
            return
        if path == "/api/live/session":
            if not release_calls:
                route.fulfill(json=state)
            elif len(release_calls) < 2:
                release_calls.append("draining")
                route.fulfill(json={"releasing": True})
            else:
                release_calls.append("done")
                route.fulfill(status=204)
        elif path == "/api/live/profiles":
            route.fulfill(json={"profiles": [dict(PROFILE, remote=True)]})
        elif path == "/api/live/sessions/shared/command":
            command = route.request.post_data_json
            commands.append(command)
            if command["action"] == "move":
                state.update(step=3, episode={"controlStep": 3}, holdAction=[0.35, 0.03])
                route.fulfill(json=state)
            else:
                state.update(
                    controlToken="closed",
                    recording=None,
                    lastRecording={"id": "take-1", "state": "partial", "steps": 3},
                    state="ended",
                    recovery="reconnect",
                    episode={"controlStep": 3, "resetRequired": True},
                )
                route.fulfill(status=409, json={"error": "This take has ended."})
        elif path == "/api/live/sessions/shared":
            if route.request.method == "DELETE":
                release_calls.append("delete")
                route.fulfill(status=204)
            else:
                route.fulfill(json=state)
        elif path.endswith("/frame.jpg"):
            route.fulfill(body=PIXEL, content_type="image/png")
        elif path == "/api/recordings/takes":
            route.fulfill(json={"takes": []})
        else:
            route.fulfill(status=404)

    with browser.new_page() as page:
        page.route("**/*", dispatch)
        page.goto("http://frontend-review.invalid/")
        editor = page.locator("#native-panel")
        playwright.expect(editor).to_be_visible()
        editor.locator("summary").click()
        fields = page.locator("#native-action-fields input")
        playwright.expect(fields.first).to_have_value("0.1")
        fields.last.fill("0.04")
        page.locator("#live-viewport").focus()
        with page.expect_request(lambda request: request.url.endswith("/command")):
            page.keyboard.down("w")
        page.keyboard.up("w")
        playwright.expect(fields.first).to_have_value("0.35")
        playwright.expect(fields.last).to_have_value("0.04")
        playwright.expect(page.locator("#native-source")).to_contain_text("step 2")
        assert commands[0]["expectedStep"] == 2
        assert commands[0]["controlToken"] == "take-1"
        page.locator("#native-apply").click()
        playwright.expect(page.locator("#live-recording-status")).to_contain_text("Partial")
        assert commands[-1] == {
            "action": "native",
            "values": [0.35, 0.04],
            "expectedStep": 3,
            "controlToken": "take-1",
        }
        playwright.expect(page.locator("#reset-simulation")).to_be_hidden()
        playwright.expect(page.locator("#reconnect-worker")).to_be_visible()
        playwright.expect(page.locator("#session-diagnostics")).to_contain_text("230 ms")
        page.locator("#stop-simulation").click()
        playwright.expect(page.locator("#start-simulation")).to_be_enabled()
        assert release_calls == ["delete", "draining", "done"]
        assert len(commands) == 2


def test_mobile_push_recheck_binds_displayed_layout_without_manual_fields(browser):
    worker = {"instance": "room_a", "archiveSha256": "b" * 64}
    launches = []
    probes = []

    def dispatch(route):
        url = urlsplit(route.request.url)
        if _serve_page(route):
            return
        if url.path == "/api/live/session":
            route.fulfill(status=204)
        elif url.path == "/api/recordings/takes":
            route.fulfill(json={"takes": []})
        elif url.path == "/api/live/profiles":
            probes.append(url.query)
            runtime = (
                {"state": "ready", "workerCase": worker}
                if parse_qs(url.query).get("refresh") == ["1"]
                else {"state": "unavailable", "error": "Worker unavailable"}
            )
            task = {"id": "mobile_push", "label": "MobilePush", "fields": []}
            profile = dict(PROFILE, remote=True, runtime=runtime, tasks=[*PROFILE["tasks"], task])
            route.fulfill(json={"profiles": [profile]})
        elif url.path == "/api/live/sessions":
            launches.append(route.request.post_data_json)
            route.fulfill(status=409, json={"error": "Layout changed. Recheck the worker."})
        else:
            route.fulfill(status=404)

    with browser.new_page() as page:
        page.route("**/*", dispatch)
        page.goto("http://frontend-review.invalid/")
        page.get_by_role("button", name="Simulator", exact=True).click()
        page.locator('[data-task="mobile_push"]').click()
        preview = page.get_by_role("button", name="Load task")
        playwright.expect(preview).to_be_disabled()
        playwright.expect(page.locator("#camera-message")).to_have_text("Simulator unavailable")
        page.get_by_role("button", name="Recheck worker").click()
        playwright.expect(preview).to_be_enabled()
        playwright.expect(page.locator("#simulator-runtime")).to_contain_text("Layout room a")
        playwright.expect(page.locator("#simulator-launch-fields")).to_be_hidden()
        assert worker["archiveSha256"] not in page.locator("body").inner_text()
        with page.expect_response("**/api/live/sessions"):
            preview.click()
        assert probes == ["catalog=1", "catalog=1&refresh=1"]
        assert launches == [
            {
                "profile": PROFILE["id"],
                "taskId": "mobile_push",
                "options": {"instance_id": "room_a", "archive_sha256": worker["archiveSha256"]},
            }
        ]


@pytest.mark.parametrize("interrupt", ["none", "switch_tab", "camera_error", "new_owner"])
def test_reset_and_run_waits_for_the_displayed_episode(browser, interrupt):
    """Only a displayed step zero from the requested reset can promote the draft."""
    commands = []
    held_frames = []
    session = {
        "id": "shared",
        "profile": PROFILE["id"],
        "taskId": "free_play",
        "episodeId": "first",
        "step": 4,
        "state": "ready",
        "frameVersion": 5,
        "frameStep": 4,
        "camera": "topdown",
        "cameras": ["topdown"],
        "controlToken": "previous",
        "agentSkills": ["run_trajectory"],
        "agent": {"state": "idle", "owner": "manual", "available": True},
        "recordingAvailable": True,
        "recordingReady": False,
        "recordingNeedsReset": True,
    }

    def dispatch(route):
        url = urlsplit(route.request.url)
        if _serve_page(route):
            return
        if url.path == "/api/live/profiles":
            route.fulfill(json={"profiles": [PROFILE]})
        elif url.path == "/api/recordings/takes":
            route.fulfill(json={"takes": []})
        elif url.path.endswith("/frame.jpg"):
            if parse_qs(url.query)["version"] == ["6"]:
                held_frames.append(route)
            else:
                route.fulfill(body=PIXEL, content_type="image/png")
        elif url.path == "/api/live/session":
            route.fulfill(json=session)
        elif url.path == "/api/live/sessions/shared/command":
            command = route.request.post_data_json
            commands.append(command)
            if command.get("reset"):
                session.update(state="busy", frameVersion=0, controlToken="requested")
            elif command["action"] == "camera_retry":
                session.update(frameVersion=7)
            else:
                session.update(recording=TAKE | {"state": "recording"}, recordingReady=False)
            route.fulfill(json=session)
        elif url.path == "/api/live/sessions/shared":
            if session["state"] == "busy":
                session.update(
                    state="ready",
                    episodeId="second",
                    frameStep=0,
                    frameVersion=6,
                    controlToken="unexpected" if interrupt == "new_owner" else "requested",
                    step=0,
                    recordingNeedsReset=False,
                    recordingReady=True,
                )
            route.fulfill(json=session)
        else:
            route.fulfill(status=404)

    with browser.new_page() as page:
        page.route("**/*", dispatch)
        page.goto("http://frontend-review.invalid/")
        page.get_by_label("Agent instruction").fill("Move forward.")
        with page.expect_request("**/frame.jpg?version=6"):
            page.get_by_role("button", name="Reset & run").click()
        assert len(commands) == 1 and commands[0] == {
            "action": "record_begin",
            "reset": True,
            "expectedStep": 4,
            "controlToken": "previous",
            "episodeId": "first",
            "frameVersion": 5,
            "instruction": "Move forward.",
        }
        playwright.expect(page.locator("#agent-send")).to_be_disabled()
        if interrupt == "switch_tab":
            page.locator("#recordings-tab").click()
        if interrupt == "camera_error":
            held_frames[0].fulfill(status=503)
            page.get_by_role("button", name="Retry camera").click()
        else:
            held_frames[0].fulfill(body=PIXEL, content_type="image/png")
        if interrupt == "none":
            playwright.expect(page.locator("#record-save")).to_be_visible()
            assert commands[1:] == [
                {
                    "action": "record_begin",
                    "frameVersion": 6,
                    "controlToken": "requested",
                    "episodeId": "second",
                    "expectedStep": 0,
                    "instruction": "Move forward.",
                }
            ]
        else:
            if interrupt == "switch_tab":
                page.locator("#live-tab").click()
            playwright.expect(page.get_by_role("button", name="Start recording")).to_be_enabled()
            assert [cmd for cmd in commands if cmd["action"] != "camera_retry"] == commands[:1]
            playwright.expect(page.get_by_label("Agent instruction")).to_have_value("Move forward.")


def test_busy_launch_returns_to_same_selection_without_motion(browser):
    calls = []
    session = {
        "id": "busy",
        "profile": PROFILE["id"],
        "taskId": "free_play",
        "state": "error",
        "error": "Busy. GPU has insufficient memory. Existing jobs kept.",
    }

    def dispatch(route):
        path = urlsplit(route.request.url).path
        if _serve_page(route):
            return
        if path == "/api/live/session":
            route.fulfill(status=204)
        elif path == "/api/live/profiles":
            route.fulfill(json={"profiles": [dict(PROFILE, remote=True)]})
        elif path == "/api/recordings/takes":
            route.fulfill(json={"takes": []})
        elif path.startswith("/api/live/sessions"):
            calls.append((route.request.method, path))
            if route.request.method == "DELETE":
                route.fulfill(status=204)
            else:
                route.fulfill(json=session)
        else:
            route.fulfill(status=404)

    with browser.new_page() as page:
        page.route("**/*", dispatch)
        page.goto("http://frontend-review.invalid/")
        load = page.get_by_role("button", name="Load task")
        load.click(timeout=5000)
        playwright.expect(page.locator("#session-phase")).to_have_text("Busy")
        playwright.expect(page.locator("#camera-message")).to_have_text("Simulator busy")
        playwright.expect(page.locator("#camera-detail")).to_contain_text("Existing jobs kept.")
        playwright.expect(page.locator("#record-start")).to_be_hidden()
        page.get_by_role("button", name="Stop").click()
        playwright.expect(load).to_be_enabled()
        playwright.expect(page.locator("#session-case")).to_contain_text("Free play")
        assert calls == [("POST", "/api/live/sessions"), ("DELETE", "/api/live/sessions/busy")]
