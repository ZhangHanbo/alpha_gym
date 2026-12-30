"""A stove-front push must never become a burner placement."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import libero_push as push
from alpha_gym.data_engine.harness.adapters.libero_landmarks import locate
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.tamp import refinements
from alpha_gym.data_engine.privileged.push import REGION, binding
from alpha_gym.data_engine.rua.context import plan
from alpha_gym.data_engine.rua.coverage import bindings
from alpha_gym.data_engine.tasks.catalog import registered

REFS = ["libero_classic/libero_goal/5"] + [
    f"libero_pro/libero_goal_{variant}/5" for variant in ("task", "object", "lan", "swap")
]


@pytest.mark.parametrize("ref", REFS)
def test_only_exact_apron_and_requested_item(ref):
    task = registered(ref)
    text = task["instruction"]
    effect, obj = binding(ref)
    assert public_goal(text, task["environment"]) == effect == push.requested(text)
    name, profiles = bindings(ref)
    assert name == "stove_front_push" and set(profiles) == {"robot_rgbd", "benchmark_rgb"}
    for profile in profiles:
        (program,) = programs(effect, profile, registry(task["environment"], profile), {})
        assert program.calls == push.PATHS[effect]
    assert "push" in plan(text)[2]
    slide = dict(operator=effect, object=obj, container=REGION)
    clear = dict(
        operator="clear_lane", object="akita_black_bowl_1_main", container="wooden_cabinet_1_top_side"
    )

    def supports(moves):
        return bool(refinements(dict(goal=effect, alternatives=[dict(moves=moves)], selected=0), text))

    assert supports([slide])
    assert supports([clear, slide]) == (effect == "slide_plate")
    assert not supports([slide, clear])
    assert not supports([slide | dict(container="flat_stove_1_cook_region")])
    assert not supports([slide | dict(object="wine_bottle_1_main")])
    assert not supports([clear | dict(object="other"), slide])


@pytest.mark.parametrize(
    "goal,x,y",
    [("slide_plate", -0.190, -0.05), ("slide_plate", 0.055, -0.01), ("slide_cheese", -0.025, 0.13)],
)
def test_sliding_route_tracks_the_measured_geometry(goal, x, y):
    src = np.array([x, y, 0.902])
    dst = np.array([-0.05, 0.21, 0.895])
    yaw, stages = push.trajectory(goal, src, dst)
    assert len(stages) + 2 == len(push.PATHS[goal])
    assert stages[0][1][2] - stages[1][1][2] == pytest.approx(0.15)
    assert (abs(yaw) > 1.5) == (x < -0.1)
    shift = np.array([0.012, -0.025, 0.015])
    _, other = push.trajectory(goal, src + shift, dst + shift)
    for (_, point, _), (_, moved, _) in zip(stages, other, strict=True):
        np.testing.assert_allclose(point + shift, moved)
    with pytest.raises(ValueError):
        push.trajectory(goal, dst, src)


def test_no_motion_without_both_visible_landmarks():
    calls = []

    def call(tool, **kwargs):
        calls.append((tool, kwargs["query"]))
        return (
            dict(status="success", frame="world", position=[0, 0, 0.9])
            if len(calls) == 1
            else dict(status="uncertain")
        )

    ctx = SimpleNamespace(call=call, obs={"instruction": "Push the plate to the front of the stove"})
    assert push.push(ctx, "slide_cheese") == "unsupported"
    assert not calls
    assert push.push(ctx, "slide_plate") == "uncertain"
    assert calls == [("locate", push.PLATE), ("locate", push.STOVE)]


@pytest.mark.parametrize("query", [push.PLATE, push.STOVE, push.CHEESE, "pudding pack"])
def test_featureless_frames_are_not_valid_detections(query):
    pytest.importorskip("cv2")
    for brightness in (0, 35, 255):
        reply = locate(dict(rgb=np.full((128, 128, 3), brightness, np.uint8)), query)
        assert reply["status"] == "uncertain" and "position" not in reply
