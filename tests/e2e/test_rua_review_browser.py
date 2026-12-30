"""Scrub a paired RUA archive through the actual local review server."""

from __future__ import annotations

import os
from threading import Thread

import pytest

from tests.unit import test_rua_review as fixtures
from tools.rua.review import Server

if os.getenv("ALPHA_GYM_REQUIRE_BROWSER") == "1":
    from playwright import sync_api as playwright
else:
    playwright = pytest.importorskip("playwright.sync_api")

paired_collection = fixtures.paired_collection
snapshot = fixtures.snapshot


@pytest.fixture
def viewer(snapshot):
    root, reference = snapshot
    with Server(root, port=0, reference=reference) as server, playwright.sync_playwright() as pw:
        try:
            chromium = pw.chromium.launch()
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc) and os.getenv("ALPHA_GYM_REQUIRE_BROWSER") != "1":
                pytest.skip("Playwright Chromium unavailable")
            raise
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            with chromium:
                yield chromium, f"http://127.0.0.1:{server.server_port}/?id={fixtures.RID}"
        finally:
            server.shutdown()
            thread.join()


def test_playback_preserves_observation_boundaries_and_separate_teacher(viewer):
    browser, url = viewer
    page = browser.new_page(viewport={"width": 1300, "height": 820})
    errors, requests = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda req: requests.append(req.url))
    find = page.locator
    expect = playwright.expect
    page.goto(url)
    expect(find("#detail")).to_be_visible()
    expect(find("#step")).to_have_text("0 步")
    expect(find("#playback")).to_be_hidden()
    expect(find("#resultFrame")).to_be_disabled()
    find("#next").click()
    expect(find("#turn")).to_contain_text("2 / 2")
    expect(find("#playback")).to_be_visible()
    find("#cameraScrub").press("ArrowRight")
    expect(find("#cameras")).to_have_attribute("data-tick", "1")
    expect(find("#scrub")).to_have_value("1")
    expect(find("#frameTime")).to_contain_text("仅供回放")
    find("#inputFrame").click()
    expect(find("#cameras")).to_have_attribute("data-tick", "0")
    expect(find("#step")).to_have_text("step 1")
    find("#play").click()
    expect(find("#resultFrame")).to_have_attribute("aria-pressed", "true")
    expect(find("#cameras")).to_have_attribute("data-tick", "5")
    expect(find("#step")).to_have_text("step 4")
    expect(find("#cameras img").first).to_have_js_property("complete", True)
    assert find("#cameras img").first.evaluate("node => node.naturalWidth") > 0
    assert all("/expert" not in r for r in requests)
    find("#play").click()
    find("#expert").click()
    expect(find("#privacy")).to_be_visible()
    expect(find("#cameras")).to_be_hidden()
    expect(find("#frameBar")).to_be_hidden()
    expect(find("#meta")).to_contain_text("2 步")
    find("#student").click()
    expect(find("#privacy")).to_be_hidden()
    expect(find("#play")).to_have_attribute("aria-pressed", "false")
    page.set_viewport_size({"width": 390, "height": 810})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors


@pytest.mark.parametrize("width", [1400, 390])
def test_deep_link_reveals_selected_slot_without_scrolling_the_sample(viewer, width):
    browser, url = viewer
    page = browser.new_page(viewport={"width": width, "height": 820})

    def many_slots(route):
        response = route.fetch()
        payload = response.json()
        current = payload["records"][0]
        # Only the original, directly linked episode is fetched from the server.
        current["slot"] = "000040010"
        extras = [dict(current, id=f"{i:032x}", slot=f"{i:09d}") for i in range(30)]
        payload["records"] = [*extras, current]
        route.fulfill(response=response, json=payload)

    page.route("**/v1/index", many_slots)
    page.goto(url)
    playwright.expect(page.locator("#detail")).to_be_visible()
    if width < 1020:
        page.locator("#browse").click()
    active = page.locator('#items button[aria-current="true"]')
    playwright.expect(active).to_contain_text("槽位 40010")
    playwright.expect(active).to_be_in_viewport(ratio=0.99)
    assert page.locator("main").evaluate("v => v.scrollTop") == 0
    page.locator("#query").fill("40010")
    playwright.expect(page.locator("#items button")).to_have_count(1)
    page.locator("#query").clear()
    playwright.expect(active).to_be_in_viewport(ratio=0.99)


def test_action_only_link_finds_its_owner_after_a_zero_action_decision(viewer):
    browser, url = viewer
    page = browser.new_page(viewport={"width": 1150, "height": 840})
    requests = []
    page.on("request", lambda req: requests.append(req.url))
    find = page.locator
    expect = playwright.expect
    for step in (0, 1, 4):
        page.goto(f"{url}&step={step}")
        expect(find("#turn")).to_contain_text("2 / 2")
        expect(find("#scrub")).to_have_value(str(step))
        expect(find("#cameras")).to_have_attribute("data-tick", str(step))
        assert "turn=1" in page.url
    page.goto(url + "&step=5")
    expect(page.get_by_text("链接中的动作步号超出这条轨迹的范围。", exact=False)).to_be_visible()
    expect(find("#detail")).to_be_hidden()
    assert not any("/expert" in r for r in requests)
    page.close()


@pytest.mark.parametrize(
    ("task", "scope"),
    [
        ("libero_classic/libero_goal/8@service", "不含厨房接触筛查"),
        ("robocasa365/CloseDrawer@restock", "未筛除与其他罐子的接触"),
    ],
)
def test_screened_badge_states_its_limits(viewer, task, scope):
    browser, url = viewer
    page = browser.new_page(viewport={"width": 390, "height": 840})

    def screen(route):
        response = route.fetch()
        payload = response.json()
        payload["records"][0].update(strict=True, screened=True, task=task)
        route.fulfill(response=response, json=payload)

    page.route("**/v1/index", screen)
    page.goto(url + "&filter=screened")
    badge = page.locator("#qualification")
    playwright.expect(badge).to_contain_text(scope)
    playwright.expect(badge).to_have_attribute("data-ready", "true")
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    page.close()


def test_contact_filter_never_promotes_a_strict_only_sample(viewer):
    browser, url = viewer
    page = browser.new_page(viewport={"width": 1280, "height": 890})
    find = page.locator
    expect = playwright.expect

    def screen(route):
        response = route.fetch()
        payload = response.json()
        payload["records"][0].update(strict=True, screened=False)
        route.fulfill(response=response, json=payload)

    page.route("**/v1/index", screen)
    page.goto(url)
    expect(find("#qualification")).to_contain_text("未进入交付子集")
    expect(find("#qualification")).to_have_attribute("data-ready", "false")
    expect(find("#screened")).to_have_text("交付子集 0")
    find("#screened").click()
    expect(find("#detail")).to_be_hidden()
    find("#strict").click()
    expect(find("#detail")).to_be_visible()
    expect(find("#qualification")).to_contain_text("仅供复盘")
    page.close()


def test_feedback_filter_opens_next_decision_and_restores_deep_links(viewer):
    browser, url = viewer
    page = browser.new_page(viewport={"width": 1200, "height": 840})
    find = page.locator
    expect = playwright.expect

    def feedback(route):
        # Supply the optional tag normally computed when sealing a review snapshot.
        response = route.fetch()
        payload = response.json()
        payload["records"][0]["after_failure"] = [1]
        payload["cohort"] = "development"
        route.fulfill(response=response, json=payload)

    def expect_decision(ordinal):
        expect(find("#turn")).to_contain_text(f"{ordinal} /")
        expect(find("#note")).to_contain_text(f"决策 {ordinal} ·")
        expect(find("#note")).to_have_attribute("title", f"原始记录从 0 编号，decision_id = {ordinal - 1}")

    page.route("**/v1/index", feedback)
    page.goto(url)
    expect(find("#version")).to_contain_text("开发回归")
    expect(find("#identity")).to_contain_text("槽位 0")
    expect_decision(1)
    find("#feedback").click()
    expect_decision(2)
    expect(find("#feedback")).to_have_attribute("aria-pressed", "true")
    assert "filter=feedback" in page.url and "turn=1" in page.url
    find("#prev").click()
    expect_decision(1)
    page.reload()
    expect_decision(1)
    page.goto(url + "&filter=feedback")
    expect_decision(2)
    page.goto(url.partition("?")[0] + "?filter=feedback")
    expect_decision(2)
    find("#query").fill("unknown")
    expect(find("#detail")).to_be_hidden()
    find("#query").clear()
    expect_decision(2)
    page.close()


def test_empty_filters_never_leave_a_stale_sample_visible(viewer, snapshot, monkeypatch):
    browser, url = viewer
    page = browser.new_page(viewport={"width": 1300, "height": 820})
    errors, requests = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda req: requests.append(req.url))
    find = page.locator
    expect = playwright.expect
    page.goto(url)
    expect(find("#detail")).to_be_visible()
    expect(find("#strict")).to_be_hidden()
    fixtures.add_strict(snapshot, monkeypatch)
    find("#update").click()
    expect(find("#strict")).to_be_visible()
    find("#strict").click()
    expect(find("#qualification")).to_contain_text("严格入选")
    find("#expert").click()
    expect(find("#privacy")).to_be_visible()
    find("#query").fill("does-not-exist")
    expect(find("#detail")).to_be_hidden()
    expect(find("#status")).to_contain_text("没有样本")
    expect(find("#total")).to_have_text("0 / 1")
    assert "id=" not in page.url
    find("#query").clear()
    expect(find("#detail")).to_be_visible()
    expect(find("#student")).to_have_attribute("aria-pressed", "true")
    expect(find("#privacy")).to_be_hidden()
    find("#long").click()
    expect(find("#detail")).to_be_hidden()
    find("#all").click()
    expect(find("#detail")).to_be_visible()
    assert sum(req.endswith("/expert") for req in requests) == 1
    assert not errors
