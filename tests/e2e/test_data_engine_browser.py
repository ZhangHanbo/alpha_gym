"""Drive the real dashboard with recorded streams and controlled replay responses."""

import os
from io import BytesIO
from pathlib import Path
from threading import Thread
from urllib.parse import urljoin

import pytest
from PIL import Image

from alpha_gym.dashboard.server import ReplayServer
from alpha_gym.data_engine.datasets.export import export
from alpha_gym.data_engine.tasks import generate_cases, generate_tasks
from alpha_gym.data_engine.util import write
from tests.fixtures.dashboard_pairs import record_pair
from tests.fixtures.data_engine import record_branch, record_episode

if os.getenv("ALPHA_GYM_REQUIRE_BROWSER") == "1":
    from playwright import sync_api as playwright
else:
    playwright = pytest.importorskip("playwright.sync_api")


def _legacy_examples(root):
    sam = root / "masks/episodes/03-000/00"
    rgb = root / "rgb/episodes/03-000/01"
    record_episode(sam, masks=True)
    record_episode(rgb, "benchmark_rgb")
    export([rgb], root / "training", "agent_tool_call", "benchmark_rgb", diagnostic=True)
    write(
        root / "unused/manifest.json",
        dict(schema="alpha_gym.tamp.export/v1", episodes=0, samples=0, view="preference"),
    )
    (root / "unused/samples.jsonl").touch()


@pytest.fixture(scope="module")
def browser(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("data-engine")
    if getattr(request, "param", None) == "trace-v2":
        row = generate_cases(generate_tasks("libero_classic", "composition"), 1)["records"][0]
        record_branch(root / "run" / "episodes" / row["id"] / "00", row)
    elif getattr(request, "param", None) == "paired":
        record_pair(root)
    else:
        _legacy_examples(root)
    with ReplayServer(0, repository=Path(__file__).resolve().parents[2], data_root=root) as server:
        server.output_root = root
        server.recording_root = root / "interactive"
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            with playwright.sync_playwright() as pw:
                try:
                    chromium = pw.chromium.launch(args=["--enable-unsafe-swiftshader"])
                except playwright.Error as error:
                    if (
                        "Executable doesn't exist" in str(error)
                        and os.getenv("ALPHA_GYM_REQUIRE_BROWSER") != "1"
                    ):
                        pytest.skip("Playwright Chromium is unavailable")
                    raise
                with chromium:
                    yield chromium, f"http://127.0.0.1:{server.server_port}/#view=data-engine"
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def page(browser):
    chromium, url = browser
    errors, commands = [], []
    with chromium.new_page(viewport={"width": 1440, "height": 900}) as page:
        page.set_default_timeout(5000)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("request", lambda r: commands.append(r.url) if "/api/live/sessions" in r.url else None)
        page.goto(url)
        page.locator('.de-pane[data-kind="mask"][data-step="0"]').wait_for()
        yield page
        assert not errors and not commands


def test_multimodal_step_alignment_and_inspection(page):
    loc = page.locator
    expect = playwright.expect
    expect(loc("#data-engine-tab")).to_have_attribute("aria-pressed", "true")
    expect(loc("#recordings-view")).to_be_hidden()
    expect(loc("#live-view")).to_be_hidden()
    expect(loc(".de-pane:visible[data-step='0']")).to_have_count(3)
    expect(loc(".de-pane-masks:visible option")).to_have_count(2)
    page.get_by_role("button", name="4 views").click()
    expect(loc(".de-pane:visible[data-step='0']")).to_have_count(4)
    expect(loc('.de-pane[data-kind="cloud"] canvas.de-pane-cloud')).to_be_visible()
    page.get_by_role("button", name="3 views").click()
    loc(".de-pane-kind").nth(2).select_option("cloud")
    loc(".de-view-hold").click()
    expect(loc(".de-view-hold")).to_have_attribute("aria-pressed", "false")
    loc("#de-next").click()
    expect(loc(".de-pane-gap:visible")).to_have_count(2)
    expect(loc('.de-pane[data-kind="rgb"]:visible')).to_have_attribute("data-step", "1")
    loc("#de-stride").select_option("depth")
    loc("#de-next").click()
    expect(loc("#de-index")).to_have_value("2")
    expect(loc(".de-pane-gap:visible")).to_have_count(1)
    loc("#de-verify").click()
    expect(loc("#de-check")).to_have_attribute("data-ok", "true")
    expect(loc(".de-meta-column")).to_contain_text("libero_goal/0")
    expect(loc(".de-step-data")).to_contain_text("No outgoing action")
    loc('[data-open-file="public/rgb-000002.npz"]').click()
    expect(loc(".de-file-preview")).to_be_visible()
    page.get_by_role("button", name="Schema", exact=True).click()
    expect(loc(".de-file-schema")).to_contain_text("uint8")
    page.get_by_role("button", name="Tool calls", exact=True).click()
    loc(".de-call .de-link").first.click()
    expect(loc("#de-index")).to_have_value("0")
    page.get_by_role("button", name="State & action").click()
    expect(loc(".de-plot").first).to_be_visible()
    loc("[data-dim='0']").first.click()
    expect(loc(".de-plot polyline").first).to_be_hidden()
    page.get_by_role("button", name="Overview", exact=True).click()
    expect(loc(".de-step-data")).to_contain_text("rgb-000000.npz")
    expect(loc(".de-step-data")).not_to_contain_text("private-world")
    loc("#de-private").check()
    expect(loc(".de-step-data")).to_contain_text("private-world")
    loc('[data-open-file="private/world.jsonl"]').click()
    page.get_by_role("button", name="Raw", exact=True).click()
    expect(loc(".de-file-raw-line").first).to_contain_text("private-world")
    loc("#de-sidebar").click()
    expect(loc(".de-browser")).to_be_hidden()
    page.set_viewport_size({"width": 390, "height": 800})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_sparse_streams_hold_last_measurement_per_camera(page):
    loc, expect = page.locator, playwright.expect
    # Give the last RGB a distinct color so a stale mask over a moving background fails.
    last = BytesIO()
    Image.new("RGB", (3, 2), "red").save(last, "PNG")
    page.route(
        "**/frames/2/rgb?*", lambda route: route.fulfill(body=last.getvalue(), content_type="image/png")
    )

    def pixels(pane):
        return pane.locator(".de-pane-layer canvas").first.evaluate("canvas => canvas.toDataURL()")

    expect(loc(".de-view-hold")).to_have_attribute("aria-pressed", "true")
    page.get_by_role("button", name="4 views").click()
    mask = loc('.de-pane[data-kind="mask"]')
    rgb = loc('.de-pane[data-kind="rgb"]')
    original = pixels(mask)
    loc("#de-next").click()
    expect(rgb).to_have_attribute("data-step", "1")
    expect(loc('.de-pane[data-held][data-step="0"] .de-pane-step')).to_have_text(["Held #0"] * 3)
    loc("#de-next").click()
    expect(loc('.de-pane[data-step="2"]')).to_have_count(3)
    expect(mask).to_have_attribute("data-step", "0")
    expect(mask.locator(".de-pane-step")).to_have_text("Held #0")
    assert pixels(mask) == original != pixels(rgb)
    mask.locator(".de-pane-step").click()
    expect(loc(".de-file-work")).to_contain_text("public/b.npz")
    expect(loc(".de-file-array")).to_have_value("mask_1")
    loc("#de-prev").click()
    expect(loc('.de-pane[data-step="0"] .de-pane-step')).to_have_text(["Held #0"] * 3)
    mask.locator(".de-pane-camera").select_option("robot0_eye_in_hand")
    expect(mask.locator(".de-pane-gap")).to_be_visible()
    expect(mask.locator(".de-pane-layer")).to_be_hidden()
    mask.locator(".de-pane-camera").select_option("agentview")
    expect(mask.locator(".de-pane-step")).to_have_text("Held #0")
    loc(".de-file-array").select_option("mask_0")
    loc(".de-array-buttons button", has_text="View camera").click()
    expect(loc("#de-index")).to_have_value("0")
    expect(mask.locator(".de-pane-masks select")).to_have_value("0")


def test_mask_before_first_measurement_and_after_backward_seek(page):
    # Reuse the fixture's mask bytes at two later steps, leaving the initial view empty.
    current = page.locator('.de-episode[aria-current="true"]')
    endpoint = f"**/api/data-engine/episodes/{current.get_attribute('data-episode')}"

    def later_masks(route):
        data = route.fetch().json()
        data["masks"] = [dict(data["masks"][0], step=i) for i in (1, 2)]
        route.fulfill(json=data)

    def original_mask(route):
        url = route.request.url
        route.continue_(url=url.replace("/frames/1/", "/frames/0/").replace("/frames/2/", "/frames/0/"))

    page.route(endpoint + "?*", later_masks)
    page.route(endpoint + "/frames/*/mask?*", original_mask)
    current.click()
    mask = page.locator('.de-pane[data-kind="mask"]')
    playwright.expect(mask.locator(".de-pane-gap")).to_be_visible()
    for button, step in (("next", 1), ("next", 2), ("prev", 1)):
        page.locator("#de-" + button).click()
        playwright.expect(mask).to_have_attribute("data-step", str(step))
    page.locator("#de-prev").click()
    playwright.expect(mask.locator(".de-pane-gap")).to_be_visible()


def test_search_export_navigation_and_private_reset(page):
    loc = page.locator
    expect = playwright.expect
    loc(".de-search input").fill("03-000")
    loc("#de-filter").click()
    loc('[data-filter="modality"]').select_option("mask")
    expect(loc(".de-episode:visible")).to_have_count(1)
    loc('[data-kind="export"]').click()
    loc(".de-group > summary").first.click()
    loc(".de-episode").first.click()
    expect(loc("#de-private")).to_be_hidden()
    page.get_by_role("button", name="Samples", exact=True).click()
    expect(loc(".de-inspector-body")).to_contain_text("carry")
    page.get_by_role("button", name="Overview", exact=True).click()
    loc("[data-source]").click()
    expect(loc("#de-private")).to_be_visible()
    expect(loc(".de-related")).to_contain_text("training/sample-000000")
    expect(loc(".de-pane-kind:visible").first.locator("option")).to_have_count(1)
    loc("#de-private").check()
    expect(loc('.de-pane[data-kind="depth"]:visible')).to_have_count(1)
    loc("#recordings-tab").click()
    expect(loc("#data-engine-view")).to_be_hidden()
    loc("#data-engine-tab").click()
    expect(loc("#de-private")).not_to_be_checked()
    expect(loc('.de-pane[data-kind="rgb"]:visible')).to_have_count(2)


def test_task_navigation_and_record_links(page):
    loc, expect = page.locator, playwright.expect
    expect(loc(".de-group")).to_have_count(1)
    expect(loc(".de-episode")).to_have_count(2)
    expect(loc(".de-branch")).to_have_text(["Branch 00", "Branch 01"])
    expect(loc(".de-group > summary")).to_contain_text("libero_goal/0")
    expect(loc(".de-meta-column")).to_contain_text("03-000")
    loc('[data-open-file="metadata.json"]').click()
    expect(loc(".de-file-name")).to_contain_text("metadata.json")
    expect(loc(".de-file-work")).to_contain_text("robot_rgbd")
    expect(loc('.de-file-tree [data-path="result.json"]')).to_have_count(0)
    loc("#de-private").check()
    expect(loc('.de-file-tree [data-path="result.json"]')).to_be_visible()
    expect(loc(".de-file-name")).to_contain_text("metadata.json")
    loc('.de-file-tree [data-path="result.json"]').click()
    expect(loc(".de-file-highlights")).to_contain_text("Outcome")
    loc("#de-private").uncheck()
    expect(loc(".de-file-name")).to_contain_text("observations.jsonl")
    expect(loc('.de-file-tree [data-path="result.json"]')).to_have_count(0)
    page.get_by_role("button", name="Overview", exact=True).click()
    loc("#de-next").click()
    expect(loc("[data-step-label]")).to_have_text("#1")
    loc('[data-open-file="public/actions.jsonl"][data-record="1"]').click()
    expect(loc('.de-file-table tr[aria-selected="true"]')).to_have_attribute("data-row", "1")
    expect(loc(".de-file-pin")).to_have_attribute("aria-pressed", "false")
    loc(".de-file-pin").click()
    loc("#de-prev").click()
    expect(loc("#de-index")).to_have_value("0")
    expect(loc('.de-file-table tr[aria-selected="true"]')).to_have_attribute("data-row", "1")
    loc(".de-file-pin").click()
    expect(loc('.de-file-table tr[aria-selected="true"]')).to_have_attribute("data-row", "0")
    loc("#de-next").click()
    expect(loc('.de-file-table tr[aria-selected="true"]')).to_have_attribute("data-row", "1")
    loc('.de-file-table button[data-seek="0"]').click()
    expect(loc("#de-index")).to_have_value("0")
    page.get_by_role("button", name="Overview", exact=True).click()
    loc('[data-open-file="public/observations.jsonl"]').click()
    expect(loc(".de-file-table")).to_be_visible()
    loc(".de-file-mode button", has_text="Raw").click()
    expect(loc(".de-file-raw-line").first).to_contain_text("time_ns")
    loc("#de-filter").click()
    loc('[data-filter="profile"]').select_option("benchmark_rgb")
    expect(loc(".de-episode:visible")).to_have_count(1)
    loc(".de-episode:visible").click()
    expect(loc(".de-meta-column")).to_contain_text("benchmark_rgb")
    expect(loc(".de-meta-column")).to_contain_text("training/sample-000000")


def test_early_file_search_preserves_filter_and_target_array(page):
    loc, expect = page.locator, playwright.expect
    page.get_by_role("button", name="Files", exact=True).click()
    loc(".de-file-filter").fill("b.npz")
    expect(loc(".de-file-name")).to_be_visible()
    expect(loc(".de-file-filter")).to_have_value("b.npz")
    loc('.de-file-tree [data-path="public/b.npz"]').click()
    expect(loc(".de-file-array")).to_have_value("mask_1")
    loc('.de-pane[data-kind="rgb"] .de-pane-step').click()
    expect(loc(".de-file-filter")).to_have_value("")
    expect(loc(".de-file-name")).to_contain_text("public/rgb-000000.npz")
    expect(loc(".de-file-array")).to_have_value("agentview")


def test_empty_export_files_without_a_selected_episode(page):
    loc, expect = page.locator, playwright.expect
    loc('[data-kind="export"]').click()
    group = loc(".de-group", has_text="unused")
    group.locator("summary").click()
    group.locator('[data-group-file="manifest.json"]').click()
    expect(loc(".de-file-highlights")).to_contain_text("preference")
    expect(loc("#de-verify")).to_be_hidden()
    expect(loc(".de-pane:visible")).to_have_count(0)
    group.locator('[data-group-file="samples.jsonl"]').click()
    expect(loc(".de-file-name")).to_contain_text("samples.jsonl")
    expect(loc(".de-file-work")).to_contain_text("0 records")


def test_comparison_scrub_and_cleanup(page):
    loc = page.locator
    released = []
    episode = loc('.de-tree [aria-current="true"]').get_attribute("data-episode")
    frame_url = f"/api/data-engine/episodes/{episode}/frames/0/rgb?camera=agentview"
    frame = page.request.get(urljoin(page.url, frame_url)).body()

    def replay(route):
        if route.request.method == "DELETE":
            released.append(route.request.url)
            return route.fulfill(json={})
        if "/frames/" in route.request.url:
            return route.fulfill(body=frame, content_type="image/jpeg")
        return route.fulfill(
            json={
                "id": "job1",
                "step": 2,
                "steps": 2,
                "status": "complete",
                "error": None,
                "maxError": 0.01,
                "divergence": {"field": "proprioception", "step": 1, "error": 0.01},
            }
        )

    page.route("**/api/data-engine/replays**", replay)
    loc("#de-replay").click()
    playwright.expect(loc(".de-replay")).to_contain_text("Diverged")
    loc("[data-jump]").click()
    playwright.expect(loc('.de-pane:visible[data-step="1"]')).to_have_count(2)
    playwright.expect(loc('.de-pane:visible[data-kind="sim"]')).to_have_count(1)
    with page.expect_request(lambda r: r.method == "DELETE" and "replays/job1" in r.url):
        loc("#recordings-tab").click()
    playwright.expect(loc("#recordings-view")).to_be_visible()
    assert released


def test_seek_ahead_waits_for_matching_simulation_frame(page):
    loc = page.locator
    episode = loc('.de-tree [aria-current="true"]').get_attribute("data-episode")
    frame_url = f"/api/data-engine/episodes/{episode}/frames/1/rgb?camera=agentview"
    frame = page.request.get(urljoin(page.url, frame_url)).body()
    state = {"id": "slow", "step": -1, "steps": 2, "status": "starting", "maxError": 0}
    fetched = []

    def replay(route):
        if "/frames/" in route.request.url:
            fetched.append(route.request.url)
            return route.fulfill(body=frame, content_type="image/jpeg")
        return route.fulfill(json=state)

    page.route("**/api/data-engine/replays**", replay)
    loc("#de-replay").click()
    playwright.expect(loc(".de-replay")).to_contain_text("starting")
    loc("#de-next").click()
    playwright.expect(loc('.de-pane[data-kind="rgb"]:visible')).to_have_attribute("data-step", "1")
    playwright.expect(loc(".de-pane-gap:visible")).to_contain_text("Waiting for simulation")
    state.update(step=0, status="running")
    playwright.expect(loc(".de-replay")).to_contain_text("running")
    assert not fetched
    state.update(step=2, status="complete")
    playwright.expect(loc('.de-pane[data-kind="sim"]:visible')).to_have_attribute("data-step", "1")
    assert len(fetched) == 1 and "/frames/1?" in fetched[0]
    loc('[data-cmd="stop"]').click()
    playwright.expect(loc("#de-index")).to_have_value("1")
    playwright.expect(loc(".de-pane:visible")).to_have_count(3)


def test_lost_replay_returns_to_recorded_streams(page):
    def replay(route):
        if route.request.method == "POST":
            return route.fulfill(json={"id": "expired", "step": -1, "steps": 2, "status": "starting"})
        route.fulfill(status=400, json={"error": "Unknown replay job."})

    page.route("**/api/data-engine/replays**", replay)
    page.locator("#de-replay").click()
    playwright.expect(page.locator("#de-message")).to_have_text("Unknown replay job.")
    playwright.expect(page.locator("#de-replay")).to_be_enabled()
    playwright.expect(page.locator(".de-replay")).to_be_hidden()
    playwright.expect(page.locator(".de-pane:visible[data-step='0']")).to_have_count(3)


@pytest.mark.parametrize("browser", ["trace-v2"], indirect=True)
def test_decision_and_zarr_navigation(browser):
    chromium, url = browser
    errors = []
    with chromium.new_page(viewport={"width": 1440, "height": 900}) as page:
        page.set_default_timeout(5000)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(url)
        loc, expect = page.locator, playwright.expect
        expect(loc(".de-meta-column")).to_contain_text("Run throughput")
        expect(loc(".de-meta-column")).to_contain_text("Generated composition")
        expect(loc(".de-meta-column")).to_contain_text("Match declared profile")
        expect(loc(".de-meta-column")).not_to_contain_text("Branch lineage")
        loc("#de-private").check()
        expect(loc(".de-meta-column")).to_contain_text("Branch lineage")
        page.get_by_role("button", name="Tool calls", exact=True).click()
        expect(loc(".de-inspector-body")).to_contain_text("2 of 3 requested calls executed")
        expect(loc(".de-call > .de-call")).to_have_count(2)
        page.get_by_role("button", name="Overview", exact=True).click()
        loc('[data-open-file="public/cameras.zarr/agentview/0.0.0.0"]').click()
        expect(loc(".de-file-array")).to_have_attribute("aria-label", "Zarr array")
        expect(loc(".de-file-array option")).to_have_count(2)
        loc(".de-file-array").select_option("agentview@1")
        expect(loc(".de-array-buttons")).to_contain_text("Step 1")
        expect(loc(".de-array-values")).to_contain_text("42")
        expect(loc(".de-array-values")).to_be_visible()
        assert not errors


@pytest.mark.parametrize("browser", ["paired"], indirect=True)
def test_paired_scene_branch_alignment_and_controller_ownership(browser):
    chromium, url = browser
    errors, commands = [], []
    with chromium.new_page(viewport={"width": 1440, "height": 1000}) as page:
        page.set_default_timeout(5000)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("request", lambda r: commands.append(r.url) if r.method != "GET" else None)
        page.goto(url)
        loc, expect = page.locator, playwright.expect
        group = loc(".de-group > summary")
        expect(group).to_contain_text("66.7% success in view")
        loc("#de-filter").click()
        loc('[data-filter="arm"]').select_option("C")
        expect(group).to_contain_text("50% success in view")
        loc('[data-filter="member"]').select_option("A")
        expect(group).to_contain_text("100% success in view")
        expect(loc(".de-count")).to_have_text("1/3")
        loc(".de-episode").click()
        expect(loc("[data-compare] option")).to_have_count(3)
        loc("[data-compare]").select_option(index=1)
        expect(loc(".de-primary-caption")).to_contain_text("Scene A")
        expect(loc(".de-secondary-caption")).to_contain_text("Scene B")
        expect(loc(".de-secondary-caption b")).to_have_text("tracking_error")
        expect(loc(".de-secondary-caption small")).to_have_text("place")
        expect(loc("#de-replay")).to_be_hidden()
        expect(loc(".de-rails")).to_contain_text("Controller")
        loc("#de-stride").select_option("segments")
        loc("#de-next").click()
        expect(loc("#de-views .de-pane:visible")).to_have_attribute("data-step", "1")
        expect(loc(".de-second .de-pane:visible")).to_have_attribute("data-step", "2")
        loc("[data-align]").select_option("steps")
        expect(loc(".de-second .de-pane:visible")).to_have_attribute("data-step", "1")
        with page.expect_response("**/catalog?refresh=1"):
            loc("#de-refresh").click()
        expect(loc("#de-refresh")).to_be_enabled()
        expect(loc(".de-count")).to_have_text("1/3")
        expect(loc(".de-secondary-caption")).to_contain_text("Scene B")
        expect(loc("[data-align]")).to_have_value("steps")
        expect(loc(".de-second .de-pane:visible")).to_have_attribute("data-step", "1")
        page.get_by_role("button", name="Controllers", exact=True).click()
        expect(loc(".de-call")).to_have_count(2)
        part = loc(".de-call.is-current")
        expect(part).to_contain_text("descend")
        part.locator(":scope > summary").click()
        expect(part).to_contain_text("controller / move")
        part.locator('[data-open-file="public/controller_segments.jsonl"]').click()
        expect(loc(".de-file-work")).to_contain_text("controller_segments.jsonl")
        page.get_by_role("button", name="Overview", exact=True).click()
        expect(loc(".de-meta-column")).not_to_contain_text("Preregistered results")
        loc("#de-private").check()
        expect(loc(".de-meta-column")).to_contain_text("Preregistered results")
        expect(loc(".de-meta-column")).to_contain_text("1 / 8")
        expect(loc("[data-align]")).to_have_value("steps")
        loc("[data-compare]").select_option(index=2)
        expect(loc(".de-secondary-caption")).to_contain_text("Branch")
        loc(".de-compare-bar button").click()
        expect(loc(".de-second")).to_be_hidden()
        expect(loc("#de-subtitle")).to_contain_text("branch")
        expect(loc("#de-private")).not_to_be_checked()
        expect(loc("#de-replay")).to_be_disabled()
        assert not errors and not commands
