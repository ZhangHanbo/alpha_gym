"""The route intervention must preserve learner mistakes and propagate all stops."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import franka_route as route
from alpha_gym.data_engine.harness.adapters.franka import Franka
from alpha_gym.data_engine.harness.contracts import EpisodeEnd


@pytest.fixture
def task(monkeypatch):
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    a = dict(xy=[0.23, 0.3], color="red", size=0.071, yaw=0.1)
    b = dict(xy=[-0.23, 0.3], color="green", size=0.052, yaw=-0.1)
    placed = dict(a, xy=[-0.31, -0.35], size=0.08)
    scene = dict(status="success", blocks=[placed, a, b], pads={"left": [-0.4, -0.3]})
    staged = dict(a, xy=[0.002, -0.035], yaw=0.2)
    events = []

    def locate(frame, profile):
        assert set(frame) == {"rgb"} and frame["rgb"] is rgb and profile == "benchmark_rgb"
        return scene

    monkeypatch.setattr(route, "locate", locate)

    def call(name, **kwargs):
        events.append((name, kwargs))
        if name == "locate":
            return scene
        if name == "plan_motion":
            return dict(status="success", plan_id=kwargs["arm"])
        if name == "execute_trajectory":
            if kwargs["plan_id"] == "right":
                scene["blocks"] = [staged]
            else:
                scene["blocks"] = [placed, dict(placed, color=b["color"])]
            return dict(status="success")
        assert name == "check_placement"
        return Franka(ctx).check_placement(**kwargs)

    class Public(dict):
        def __getitem__(self, key):
            assert key in {"instruction", "cameras"}
            return super().__getitem__(key)

        get = __getitem__

    obs = Public(instruction=route.INSTRUCTION, cameras={"base_0_rgb": {"rgb": rgb, "depth": object()}})
    ctx = SimpleNamespace(obs=obs, profile="benchmark_rgb", call=call)
    return SimpleNamespace(rgb=rgb, ctx=ctx, a=a, b=b, staged=staged, events=events, scene=scene)


def test_relay_regrounds_after_right_arm(task):
    t = task
    decision = route.choose(t.rgb)
    assert decision["tool"] == "stage_right" and decision["source"] == t.a
    np.testing.assert_allclose(decision["target"], [-0.31, -0.355])
    assert route.execute(t.ctx, decision)["status"] == "success"
    assert [name for name, _ in t.events] == ["locate"] + [
        "plan_motion",
        "execute_trajectory",
        "check_placement",
        "locate",
    ] * 2
    assert t.events[1][1] == dict(arm="right", source=t.a, target=[0.0, -0.035])
    assert t.events[5][1] == dict(arm="left", source=t.staged, target=decision["target"])


@pytest.mark.parametrize("x", [-0.1, 0.03])
def test_direct_has_no_relay(task, x):
    task.a["xy"][0] = x
    decision = route.choose(task.rgb)
    assert decision["tool"] == "direct_left"
    assert route.execute(task.ctx, decision)["status"] == "success"
    assert [kw["arm"] for k, kw in task.events if k == "plan_motion"] == ["left"]


def test_predicted_route_and_source_are_never_corrected(task):
    t = task
    assert route.choose(t.rgb)["tool"] == "stage_right"
    assert route.bind(t.rgb, "direct_left", t.b["xy"])["source"] == t.b
    decision = route.bind(t.rgb, "direct_left", [0.24, 0.3])
    assert route.execute(t.ctx, decision)["status"] == "success"
    assert [kw["arm"] for k, kw in t.events if k == "plan_motion"] == ["left"]


@pytest.mark.parametrize("failure", ["locate", "plan_motion", "execute_trajectory", "check_placement", "end"])
def test_stop_on_first_failure_or_boundary(task, failure):
    t = task
    invoke = t.ctx.call
    status = dict(status="failed", reason="sentinel")

    def call(name, **kwargs):
        if name == failure:
            return status
        if failure == "end" and name == "execute_trajectory":
            raise EpisodeEnd
        return invoke(name, **kwargs)

    t.ctx.call = call
    decision = route.choose(t.rgb)
    if failure == "end":
        with pytest.raises(EpisodeEnd):
            route.execute(t.ctx, decision)
    else:
        assert route.execute(t.ctx, decision) == status
    assert all(kw.get("arm") != "left" for _, kw in t.events)


def test_invalid_or_stale_inputs_never_move(task):
    t = task
    assert route.choose(t.rgb[:, :, 0])["tool"] == "abstain"
    for tool, point in [("carry", [0, 0]), ("stage_right", [np.nan, 0]), ("direct_left", [1])]:
        assert route.bind(t.rgb, tool, point)["tool"] == "abstain"
    d = route.choose(t.rgb)
    assert route.execute(t.ctx, dict(d, target=[1, 2]))["status"] == "refused"
    t.scene["blocks"] = [t.b]
    assert route.execute(t.ctx, d)["status"] == "refused"
    t.scene["blocks"] = []
    assert route.choose(t.rgb)["tool"] == "abstain"
    t.ctx.obs["instruction"] = "move every red block to the left target zone."
    assert route.execute(t.ctx, d)["status"] == "refused"
    assert all(k == "locate" for k, _ in t.events)
