"""The plate is movable. Colored markers belong to the table."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import libero_service, service_rgb


@pytest.mark.parametrize("profile", ["robot_rgbd", "benchmark_rgb"])
@pytest.mark.parametrize("shift", [0.022, 0.24, np.nan])
def test_refresh_only_accepts_nearby_plate(profile, shift, monkeypatch):
    sensor = libero_service.ServiceMap()
    original = np.array([0.04, 0.235, 0.91])
    sensor.stations = {"plate": original.copy()}
    measured = original - [0, shift, 0]
    monkeypatch.setattr(
        libero_service, "locate", lambda *args: dict(status="success", position=measured.tolist())
    )
    monkeypatch.setattr(service_rgb, "plate_position", lambda rgb: measured)
    estimate = sensor.locate({"rgb": None}, "plate", profile)
    if shift < 0.06:
        assert estimate["status"] == "success"
        np.testing.assert_array_equal(sensor.stations["plate"], measured)
    else:
        assert estimate["status"] == "uncertain"
        np.testing.assert_array_equal(sensor.stations["plate"], original)


@pytest.mark.parametrize(
    ("source", "destination"), [("green", "blue"), ("blue", "yellow"), ("yellow", "plate")]
)
def test_safe_rim_grasp_and_fresh_destination(source, destination):
    sensor = libero_service.ServiceMap()
    sensor.stations[destination] = np.array([0.05, 0.21, 0.9])
    calls = []
    path = {}

    def call(tool, *, query):
        calls.append((tool, query))
        return dict(status="success", position=[0.03, 0.19, 0.91] if query == "plate" else [0, 0.0, 0.94])

    def run(orientation, stages):
        path.update({name: target for name, target, *rest in stages})
        return dict(status="failed", stage="approach")

    sensor.transfer(
        SimpleNamespace(ctx=SimpleNamespace(call=call), _run=run),
        f"third bowl from {source}",
        destination,
        retry=False,
    )
    assert calls[0] == ("locate", "bowl at " + source)
    if destination == "plate":
        assert calls[1] == ("locate", "plate")
        np.testing.assert_allclose(path["lower"], [0.03, 0.234, 0.991])
    else:
        assert len(calls) == 1
        offset = -0.044 if source == "blue" else 0.044
        assert path["descend"][1] == pytest.approx(offset)
        assert path["lower"][1] == pytest.approx(0.21 + offset)


def test_no_motion_when_plate_is_lost():
    sensor = libero_service.ServiceMap()
    sensor.stations["plate"] = np.array([0.05, 0.2, 0.9])

    def call(tool, *, query):
        if query == "plate":
            return dict(status="uncertain", reason="occluded")
        return dict(status="success", position=[0.0, 0.0, 0.94])

    result = sensor.transfer(
        SimpleNamespace(ctx=SimpleNamespace(call=call)), "third bowl from yellow", "plate", retry=False
    )
    assert result == dict(status="uncertain", reason="occluded")


@pytest.mark.parametrize(
    ("width", "visible", "status"),
    [(0.052, True, "success"), (0.052, False, "uncertain"), (0.018, True, "failed")],
)
def test_partial_aperture_requires_unload_and_visual_confirmation(width, visible, status):
    sensor = libero_service.ServiceMap()
    sensor.stations["blue"] = np.array([0.01, 0.08, 0.9])
    paths = []

    def call(tool, *, query):
        assert tool == "locate"
        if query == "bowl at blue" and not visible:
            return dict(status="uncertain")
        return dict(status="success", position=[0.01, 0.08, 0.95])

    def run(q, stages):
        paths.append([n for n, *_ in stages])
        if len(paths) == 1:
            return dict(
                status="failed",
                stage="release",
                reason="no_gripper_convergence",
                measurements=dict(gripper_width_m=width),
            )
        return dict(stage="verify", status="uncertain")

    robot = SimpleNamespace(ctx=SimpleNamespace(call=call), _run=run)
    result = sensor.transfer(robot, "second bowl from green", "blue", retry=False)
    assert result["status"] == status
    if width < 0.04:
        assert len(paths) == 1
    else:
        assert paths[1] == ["lift_clear", "reopen", "retreat", "clear_view"]


def test_slip_before_lowering_interrupts_motion_and_requires_a_fresh_image():
    from alpha_gym.data_engine.harness.adapters.libero import Libero
    from alpha_gym.data_engine.harness.adapters.service_order import ORDER

    sensor = libero_service.ServiceMap()
    sensor.stations["blue"] = np.array([0.01, 0.08, 0.9])
    phases = []
    checks = []

    def locate(tool, *, query):
        checks.append(query)
        assert tool == "locate"
        if query == "bowl at blue":
            return dict(status="uncertain", reason="occlusion")
        return dict(status="success", position=[0.01, 0.08, 0.95])

    robot = Libero(SimpleNamespace(call=locate, obs={"instruction": ORDER}))

    def stage(name, *args):
        phases.append(name)
        return dict(
            status="success", measurements={"gripper_width_m": 0.002 if name == "transport" else 0.04}
        )

    robot.stage = stage
    result = sensor.transfer(robot, "second bowl from green", "blue", retry=False)
    assert result["status"] == "uncertain"
    assert phases[-4:] == ["transport", "reopen", "retreat", "clear_view"]
    assert "lower" not in phases
    assert checks == ["bowl at green", "bowl at blue", "bowl at green"]


def test_empty_lift_withdraws_at_source_and_retry_changes_vertical_contact():
    from alpha_gym.data_engine.harness.adapters.libero import Libero
    from alpha_gym.data_engine.harness.adapters.service_order import ORDER
    from alpha_gym.data_engine.rua.context import annotate

    sensor = libero_service.ServiceMap()
    sensor.stations["yellow"] = np.array([-0.20, 0.085, 0.90])
    args = dict(object="third bowl from blue", target="yellow")
    rows = []

    def locate(tool, *, query):
        assert tool == "locate"
        if query == "bowl at yellow":
            return dict(status="uncertain")
        return dict(status="success", position=[0.005, 0.09, 0.952])

    def stage(name, pos, q, grip, steps, speed):
        rows.append((name, pos, speed))
        width = 0.0022 if name == "lift" else 0.04
        return dict(status="success", measurements=dict(gripper_width_m=width))

    robot = Libero(SimpleNamespace(call=locate, obs=dict(instruction=ORDER)))
    robot.stage = stage
    paths = []
    for retry in (False, True):
        rows.clear()
        result = sensor.transfer(robot, args["object"], args["target"], retry=retry)
        assert result["recoverable"] is not retry
        assert [s[0] for s in rows][-4:] == ["lift", "reopen", "retreat", "clear_view"]
        path = {k: (pos, v) for k, pos, v in rows}
        assert "transport" not in path and "lower" not in path
        np.testing.assert_allclose(path["retreat"][0][:2], path["descend"][0][:2])
        paths.append(path)
    assert paths[1]["descend"][0][2] > paths[0]["descend"][0][2]
    assert paths[1]["lift"][1] < paths[0]["lift"][1]
    action = dict(tool="carry", arguments=dict(args, rim_radius_m=0.047))
    assert "slower" in annotate(ORDER, [action], None)["rationale"]
