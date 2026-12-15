"""Browse the real offline catalog in Chromium, with every simulator disconnected."""

import json
import os
from threading import Thread
from urllib.parse import parse_qs, urlsplit

import pytest

from tools.replay_server import ReplayServer

if os.getenv("ALPHA_GYM_REQUIRE_BROWSER") == "1":
    from playwright import sync_api as playwright
else:
    playwright = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def directory():
    with ReplayServer(0) as server, playwright.sync_playwright() as runtime:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            try:
                browser = runtime.chromium.launch()
            except playwright.Error as error:
                if os.getenv("ALPHA_GYM_REQUIRE_BROWSER") != "1" and "Executable doesn't exist" in str(error):
                    pytest.skip("Install Playwright Chromium to run the browser test.")
                raise
            with browser:
                yield browser, f"http://127.0.0.1:{server.server_port}/"
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def page(directory):
    browser, url = directory
    with browser.new_page() as page:
        page.set_default_timeout(5000)
        page.context.grant_permissions(["clipboard-read", "clipboard-write"])
        page.route(
            "**/api/catalog/runtime?*",
            lambda route: route.fulfill(json={"state": "unavailable", "error": "No runtime installed."}),
        )
        launches = []
        page.on(
            "request",
            lambda request: launches.append(request.url) if "/api/live/sessions" in request.url else None,
        )
        page.goto(url)
        page.locator('[data-profile="dual_franka"]').wait_for()
        yield page
        assert not launches


def _card(page, profile):
    page.locator(f'[data-profile="{profile}"]').click()


def _benchmark(page, profile):
    page.locator('[data-category="benchmark"]').click()
    _card(page, profile)


def _copy(page):
    with page.expect_response("**/api/catalog/resolve") as response:
        page.locator("#copy-case").click()
    assert response.value.status == 200
    playwright.expect(page.locator("#case-feedback")).to_have_text("Case JSON copied.")
    copied = json.loads(page.evaluate("navigator.clipboard.readText()"))
    assert copied == response.value.json()
    return copied


def test_playground_and_protocol_compositions_are_distinct(page):
    tasks = page.get_by_role("option").and_(page.locator("[data-task]"))
    playwright.expect(tasks).to_have_count(2)
    page.locator('[data-task="block_transfer"]').click()
    page.locator("#case-advanced summary").click()
    variant = page.locator("#legacy-variant")
    variant.select_option("dual-franka")
    playwright.expect(page.locator("#copy-case")).to_be_hidden()
    variant.select_option("")
    page.locator("#filter-preset").select_option("composition")
    playwright.expect(tasks).to_have_count(100)
    playwright.expect(page.locator("#task-range")).to_have_text("1–100 of 258")
    page.get_by_role("listbox", name="Task").press("End")
    playwright.expect(page.locator("#task-range")).to_have_text("201–258 of 258")
    playwright.expect(tasks).to_have_count(58)
    page.get_by_label("Previous task page").click()
    playwright.expect(page.locator("#task-range")).to_have_text("101–200 of 258")
    page.get_by_role("listbox", name="Task").press("ArrowUp")
    playwright.expect(page.locator("#task-range")).to_have_text("1–100 of 258")
    playwright.expect(page.locator("#launch-instance option")).to_have_count(50)
    variant.select_option("dual-franka-composition")
    _card(page, "dual_flexiv")
    page.locator('[data-task="t08"]').click()
    page.locator("#case-advanced summary").click()
    variant.select_option("dual-flexiv-t08")
    _benchmark(page, "franka_dual_pnp_compose/v1")
    playwright.expect(tasks).to_have_count(24)
    compose_card = page.locator('[data-profile="franka_dual_pnp_compose/v1"]')
    playwright.expect(compose_card).to_contain_text("24 tasks per split · 1,200 eval + 120 dev")
    playwright.expect(page.locator("#filter-preset")).to_have_count(0)
    for split, replicas in (("dev", 5), ("eval", 50)):
        page.locator("#filter-split").select_option(split)
        playwright.expect(tasks).to_have_count(24)
        playwright.expect(page.locator("#launch-instance option")).to_have_count(replicas)
        assert _copy(page)["split"] == split


def test_libero_selection_and_portable_case_links(page):
    _benchmark(page, "libero_classic")
    playwright.expect(page.locator("#task-range")).to_have_text("1–100 of 130")
    _card(page, "libero_pro")
    playwright.expect(page.locator("#task-range")).to_have_text("1–100 of 160")
    page.locator("#filter-suite").select_option("goal")
    page.locator("#filter-perturbation").select_option("task")
    playwright.expect(page.locator("[data-task]")).to_have_count(10)
    page.get_by_role("listbox", name="Task").press("ArrowDown")
    playwright.expect(page.locator("#simulator-task-id")).to_have_text("libero_goal_task/1")
    search = page.get_by_label("Find a task")
    search.fill("no such task")
    playwright.expect(page.locator("#copy-case")).to_be_hidden()
    search.fill("libero_goal_task/0")
    playwright.expect(page.locator("#simulator-task-label")).to_contain_text("bottom drawer")
    page.get_by_label("Jump to instance").fill("49")
    page.get_by_label("Jump to instance").press("Enter")
    playwright.expect(page.get_by_label("Next instance")).to_be_disabled()
    page.get_by_label("Previous instance").click()
    playwright.expect(page.locator("#launch-instance")).to_have_value("48")
    playwright.expect(page.get_by_role("button", name="Load task")).to_be_disabled()
    case = _copy(page)
    assert case["instance"] == 48 and case["task_id"] == "libero_goal_task/0"
    playwright.expect(page.locator("#session-case")).to_contain_text(
        "LIBERO-Pro / Goal / Task / 00 / Initial state 48"
    )
    page.locator("#copy-link").click()
    playwright.expect(page.locator("#case-feedback")).to_have_text("Setup link copied.")
    link = page.evaluate("navigator.clipboard.readText()")
    assert parse_qs(urlsplit(link).fragment)["view"] == ["simulator"]
    _card(page, "libero_classic")
    page.goto(link)
    playwright.expect(page.locator("#launch-instance")).to_have_value("48")
    page.reload()
    playwright.expect(page.locator("#live-tab")).to_have_attribute("aria-pressed", "true")
    assert _copy(page) == case
    with page.expect_download() as download:
        page.locator("#export-cases").click()
    records = [json.loads(line) for line in download.value.path().read_text().splitlines()]
    assert [row["instance"] for row in records] == list(range(50))
    assert records[48] == case


def test_remote_splits_and_kitchen_exclusions(page):
    _benchmark(page, "behavior_1k")
    page.locator('[data-task="boxing_food_after_dinner"]').click()
    playwright.expect(page.locator("#launch-instance option")).to_have_count(20)
    playwright.expect(page.locator("#launch-instance")).to_have_value("10")
    page.locator("#launch-split").select_option("train")
    playwright.expect(page.locator("#launch-instance option")).to_have_count(300)
    assert _copy(page)["instance"] == 1
    page.locator("#launch-instance").select_option("300")
    assert _copy(page)["instance"] == 300
    _card(page, "robocasa365")
    page.locator("#filter-task_sets").select_option("pretrain100")
    playwright.expect(page.locator("[data-task]")).to_have_count(100)
    page.locator("#filter-task_sets").select_option("")
    playwright.expect(page.locator("#task-range")).to_have_text("1–100 of 365")
    page.get_by_label("Next task page").click()
    playwright.expect(page.locator("#task-range")).to_have_text("101–200 of 365")
    page.get_by_label("Find a task").fill("AddToSoupPot")
    page.locator('[data-task="AddToSoupPot"]').click()
    playwright.expect(page.locator("#launch-instance")).to_have_count(0)
    page.locator('[data-category="playground"]').click()
    _card(page, "explore/robocasa365")
    playwright.expect(page.locator("#session-case")).to_contain_text("Exploration")
    page.locator('[data-task="CloseOven"]').click()
    page.locator("#launch-kitchen").select_option("fixed")
    playwright.expect(page.locator("#launch-layout_id option")).to_have_count(4)
    case = _copy(page)
    assert case["options"]["layout_id"] == case["options"]["style_id"] == 2
    page.locator("#launch-split").select_option("pretrain")
    case = _copy(page)
    assert (case["options"]["layout_id"], case["options"]["style_id"]) == (12, 11)
    page.locator("#launch-kitchen").select_option("auto")
    assert "layout_id" not in _copy(page)["options"]


def test_reload_follows_current_selection_without_copying_a_link(page):
    _benchmark(page, "behavior_1k")
    page.locator('[data-task="boxing_food_after_dinner"]').click()
    page.locator("#launch-split").select_option("train")
    page.locator("#launch-instance").select_option("300")
    page.reload()
    playwright.expect(page.locator("#live-tab")).to_have_attribute("aria-pressed", "true")
    playwright.expect(page.locator("#launch-instance")).to_have_value("300")
    playwright.expect(page.locator("#launch-split")).to_have_value("train")
    assert _copy(page)["task_id"] == "boxing_food_after_dinner"


@pytest.mark.parametrize("view", ["live", "record"])
def test_old_links_restore_the_same_simulator_setup_without_launching(page, view):
    page.locator("#recordings-tab").click()
    page.goto(
        f"{page.url.split('#')[0]}#view={view}&profile=dual_franka&task=block_transfer&option.seed=37"
        "&option.direction=right_to_left&option.control_mode=position"
    )
    simulator = page.get_by_role("button", name="Simulator", exact=True)
    playwright.expect(simulator).to_have_attribute("aria-pressed", "true")
    playwright.expect(page.locator("#launch-seed")).to_have_value("37")
    playwright.expect(page.locator("#launch-direction")).to_have_value("right_to_left")
    playwright.expect(page.locator("#launch-control_mode")).to_have_value("position")
    assert parse_qs(urlsplit(page.url).fragment)["view"] == ["simulator"]
    playwright.expect(page.locator("#record-tab, #view-task")).to_have_count(0)
    playwright.expect(page.locator("#start-simulation")).to_have_text("Load task")
    playwright.expect(page.locator("#agent-instruction")).to_be_hidden()
    page.reload()
    playwright.expect(page.locator("#launch-seed")).to_have_value("37")


def test_playback_and_collection_switches_keep_the_same_case_and_filters(page):
    _benchmark(page, "libero_pro")
    page.locator("#filter-suite").select_option("goal")
    page.locator("#filter-perturbation").select_option("task")
    page.get_by_label("Find a task").fill("bottom drawer")
    page.locator("#launch-instance").select_option("17")
    case = _copy(page)
    for away, back in (
        ("#recordings-tab", "#live-tab"),
        ('[data-category="playground"]', '[data-category="benchmark"]'),
    ):
        page.locator(away).click()
        page.locator(back).click()
        playwright.expect(page.locator("#filter-suite")).to_have_value("goal")
        playwright.expect(page.locator("#filter-perturbation")).to_have_value("task")
        playwright.expect(page.get_by_label("Find a task")).to_have_value("bottom drawer")
        assert _copy(page) == case


def test_manual_only_variants_and_maniskill_survive_reload(page):
    page.locator('[data-task="block_transfer"]').click()
    page.locator("#case-advanced summary").click()
    page.locator("#legacy-variant").select_option("dual-franka")
    page.reload()
    playwright.expect(page.locator("#legacy-variant")).to_have_value("dual-franka")
    playwright.expect(page.locator("#agent-instruction")).to_be_hidden()
    playwright.expect(page.locator("#copy-case")).to_be_hidden()
    for name in ("tabletop", "uplook", "fetch"):
        choice = page.get_by_label("ManiSkill example", exact=True)
        choice.select_option(name)
        page.reload()
        playwright.expect(choice).to_have_value(name)
        playwright.expect(page.locator("#agent-instruction")).to_be_hidden()
        playwright.expect(page.locator("#record-start")).to_be_hidden()


def test_remote_archive_refresh_is_explicit_and_atomic(directory, tmp_path, monkeypatch):
    from hashlib import sha256

    from alpha_gym.catalog import index_mobile, manifest_digest, mobile_archive
    from alpha_gym.dashboard.catalog import profiles

    browser, url = directory
    groups = {
        kind: [{"task_group_id": f"{kind}_layout_{i}", "task_type": kind} for i in range(20)]
        for kind in ("same_room", "cross_room")
    }
    payload = json.dumps({"dataset_version": "v1", "task_groups": groups}).encode()
    profile = tmp_path / "managed.json"
    profile.write_text(
        json.dumps(
            {
                "host": "lab-5090",
                "mobile_manifest": "/data/manifest.json",
                "mobile_sha256": sha256(payload).hexdigest(),
            }
        )
    )
    monkeypatch.setenv("ALPHA_GYM_MANAGED_PROFILE", str(profile))
    monkeypatch.delenv("ALPHA_GYM_MOBILE_PUSH_INDEX", raising=False)
    monkeypatch.delenv("ALPHA_GYM_MOBILE_PUSH_CONFIG", raising=False)
    calls = []

    def read(path, host):
        calls.append((path, host))
        return payload if len(calls) == 1 else payload + b" "

    monkeypatch.setattr(index_mobile, "read_manifest", read)

    def clear():
        for fn in (profiles, mobile_archive, manifest_digest):
            fn.cache_clear()

    clear()
    try:
        with browser.new_page() as page:
            page.set_default_timeout(7000)
            page.context.grant_permissions(["clipboard-read", "clipboard-write"])
            page.goto(url)
            _card(page, "autolife")
            page.locator('[data-task="mobile_push"]').click()
            button = page.get_by_role("button", name="Refresh layouts")
            playwright.expect(button).to_be_visible()
            assert not calls
            button.click()
            playwright.expect(page.locator("#case-feedback")).to_have_text("40 verified layouts available.")
            assert calls == [("/data/manifest.json", "lab-5090")]
            page.locator("#launch-instance").select_option("cross_room_layout_19")
            assert _copy(page)["instance"] == "cross_room_layout_19"
            button.click()
            playwright.expect(page.locator("#case-feedback")).to_contain_text("Archive version changed")
            page.reload()
            playwright.expect(page.locator("#launch-instance")).to_have_value("cross_room_layout_19")
            playwright.expect(page.locator("#launch-instance option")).to_have_count(40)
            assert len(calls) == 2
            assert (
                json.loads(profile.with_suffix(".mobile-index.json").read_text())["sha256"]
                == sha256(payload).hexdigest()
            )
    finally:
        clear()
