"""Exercise the actual dashboard, worker, and PyBullet from Chromium."""

import os
import sys
from threading import Thread

import pytest

from tools.replay_server import ReplayServer

if os.getenv("ALPHA_GYM_REQUIRE_BROWSER") == "1":
    from playwright import sync_api as playwright
else:
    playwright = pytest.importorskip("playwright.sync_api")


def test_franka_browser_reconnect_record_and_playback(tmp_path):
    if os.getenv("ALPHA_GYM_REQUIRE_BROWSER") != "1":
        pytest.importorskip("pybullet")
    # Keep recorded artifacts outside the checkout. Worker imports run from the actual repo.
    with ReplayServer(0, benchmark_python=sys.executable) as server:
        server.output_root = tmp_path / "outputs"
        server.recording_root = server.output_root / "interactive"
        server.live._recording_root = server.recording_root
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with playwright.sync_playwright() as runtime:
                try:
                    browser = runtime.chromium.launch()
                except playwright.Error as error:
                    optional = os.getenv("ALPHA_GYM_REQUIRE_BROWSER") != "1"
                    if optional and "Executable doesn't exist" in str(error):
                        pytest.skip("Install Playwright Chromium to run the browser test.")
                    raise
                with browser:
                    _record_and_play(browser, server.server_port, server.recording_root)
        finally:
            server.shutdown()
            thread.join()


def _record_and_play(browser, port, recording_root):
    page = browser.new_page()
    page.set_default_timeout(25_000)
    page.goto(f"http://127.0.0.1:{port}/")
    page.get_by_role("button", name="Record a take").click()
    page.get_by_label("Environment", exact=True).select_option("playground.franka")
    page.get_by_label("Task", exact=True).select_option("free_play")
    page.get_by_label("Scene seed", exact=True).fill("17")
    _assert_visible_before_scrolling(page, "view-task")
    page.get_by_role("button", name="View the task").click()
    start = page.get_by_role("button", name="Start recording", exact=True)
    playwright.expect(start).to_be_enabled()
    assert not recording_root.exists()
    _assert_visible_before_scrolling(page, "live-viewport", "record-start", "agent-send")
    start.click()
    status = page.locator("#live-recording-status")
    playwright.expect(status).to_have_text("Recording · 0 steps")
    page.reload()
    playwright.expect(status).to_have_text("Recording · 0 steps")
    page.get_by_role("button", name="Recordings", exact=True).click()
    page.get_by_role("button", name="Record a take", exact=True).click()
    playwright.expect(status).to_have_text("Recording · 0 steps")
    editor = page.locator("#native-panel")
    playwright.expect(editor).to_be_visible()
    if not editor.evaluate("(panel) => panel.open"):
        editor.locator("summary").click()
    page.get_by_role("button", name="Apply one step", exact=True).click()
    playwright.expect(status).to_have_text("Recording · 1 step")
    _assert_visible_before_scrolling(page, "live-viewport", "record-save", "stop-simulation")
    _reject_delayed_move(browser, page, status)
    writes = []
    page.on("request", lambda request: writes.append(request.url) if request.method != "GET" else None)
    page.get_by_role("button", name="Open take", exact=True).click()
    playwright.expect(page.locator("#take-position")).to_have_text("Initial state")
    page.wait_for_function("document.querySelector('#recorded-frame').naturalWidth > 0")
    first_frame = page.locator("#recorded-frame").get_attribute("src")
    page.get_by_role("button", name="Play", exact=True).click()
    playwright.expect(page.locator("#take-position")).to_have_text("Step 1 of 1")
    page.wait_for_function("document.querySelector('#recorded-frame').naturalWidth > 0")
    assert first_frame != page.locator("#recorded-frame").get_attribute("src")
    page.locator("#take-step").press("Home")
    playwright.expect(page.locator("#recorded-frame")).to_have_attribute("src", first_frame)
    playwright.expect(page.locator("#take-list button")).to_have_count(1)
    playwright.expect(page.locator("#take-playback button")).to_have_count(1)
    playwright.expect(page.locator("#recordings-view a[download]")).to_have_count(0)
    assert len(list(recording_root.iterdir())) == 1
    assert not writes


def _assert_visible_before_scrolling(page, *ids):
    for width, height in ((1366, 768), (390, 844), (820, 820)):
        page.set_viewport_size({"width": width, "height": height})
        page.evaluate("window.scrollTo(0, 0)")
        assert page.evaluate("document.body.scrollWidth") <= width
        for element_id in ids:
            box = page.locator(f"#{element_id}").bounding_box()
            assert box and 0 <= box["y"] and box["y"] + box["height"] <= height, (element_id, box)
    page.set_viewport_size({"width": 1366, "height": 768})


def _reject_delayed_move(browser, page, status):
    held = []
    with browser.new_page() as other:
        other.route("**/command", lambda route: held.append(route))
        other.goto(page.url)
        playwright.expect(other.locator("#live-recording-status")).to_have_text("Recording · 1 step")
        other.locator("#native-panel summary").click()
        with other.expect_request("**/command"):
            other.locator("#native-apply").click()
        page.get_by_role("button", name="Save take", exact=True).click()
        playwright.expect(status).to_have_text("Saved · 1 step")
        assert len(held) == 1
        with other.expect_response("**/command") as response:
            held[0].continue_()
        assert response.value.status == 409
        playwright.expect(other.locator("#live-recording-status")).to_have_text("Saved · 1 step")
        playwright.expect(other.locator("#live-episode-result")).to_contain_text("Step 1")
        assert len(held) == 1
