"""Check seeded kitchen ordering, directional goals and spout landmarks."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.benchmarks.robocasa365.adapter import _training_counter_order
from alpha_gym.data_engine.harness.adapters import kitchen_doors as doors
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.tamp import plan as search
from alpha_gym.data_engine.planning.tamp import refinements
from alpha_gym.data_engine.privileged import kitchen_doors as teacher
from alpha_gym.data_engine.rua.context import plan
from alpha_gym.data_engine.rua.coverage import bindings


def test_ordering_is_per_kitchen_and_keeps_the_native_sampling_population():
    left = dict(offset=[-0.2, 0.0, 0.0], size=[0.45, 0.60])
    right = dict(offset=[0.15, 0.0, 0.0], size=[0.22, 0.60])
    native = {"geom_0": right, "geom_1": left}

    class Counter:
        def get_reset_regions(self, *, ref):
            assert ref == "sink"
            return native

    class Kitchen:
        def _setup_model(self):
            self.fixtures = dict(counter=Counter(), door=SimpleNamespace())
            return self.fixtures["counter"]

    a, b = Kitchen(), Kitchen()
    original = Counter.get_reset_regions
    with pytest.raises(RuntimeError, match="retry"):
        with _training_counter_order(a, Counter):
            for _ in range(2):
                counter = a._setup_model()
                regions = counter.get_reset_regions(ref="sink")
                assert list(regions.values()) == [left, right]
                assert all(native[k] is value for k, value in regions.items())
                assert b._setup_model().get_reset_regions(ref="sink") is native
                assert Counter.get_reset_regions is original
            raise RuntimeError("retry")
    assert "_setup_model" not in vars(a)
    assert counter.get_reset_regions(ref="sink") is native
    assert list(native.values()) == [right, left]


@pytest.mark.parametrize("side,sign", [("left", 1), ("right", -1)])
def test_side_is_preserved_through_both_planners(monkeypatch, side, sign):
    instruction = f"Turn the sink spout to the {side}."
    goal = public_goal(instruction, "robocasa365")
    assert goal == "spout_turned" and side in plan(instruction)[-1]
    family, profiles = bindings("robocasa365/TurnSinkSpout")
    assert family == goal and "robot_rgbd" in profiles
    for profile in profiles:
        (program,) = programs(goal, profile, registry("robocasa365", profile), {})
        calls = []
        pos = []

        def call(tool, **args):
            calls.append(tool)
            if tool == "locate":
                assert args["query"] == "sink spout"
                return dict(status="success", frame="robot_base", position=[0.69, 0.02, 0.46], angle_rad=0.0)
            pos.append(args["position"])
            assert args["closed"] and np.isfinite(args["position"]).all()
            return dict(status="success")

        obs = dict(instruction=instruction)
        assert doors.close(SimpleNamespace(obs=obs, call=call), goal) == "uncertain"
        assert tuple(calls) == program.calls
        assert (pos[-1][1] - 0.02) * sign > 0 and (pos[0][1] - 0.02) * sign < 0
    env = SimpleNamespace(
        case=SimpleNamespace(env_id="robocasa365", task_id="TurnSinkSpout"), observe=lambda: obs
    )
    move = dict(operator="sweep_hinge", fixture="spout", object="sink_spout_joint", direction=side)
    monkeypatch.setattr(teacher, "candidates", lambda context, world, goal: [dict(moves=[move])])
    result = search(env, obs, {})
    assert result["refinement"][0]["effect"] == goal and "turned_" + side in str(result["symbolic"])
    assert not refinements(result, instruction.replace(side, "right" if side == "left" else "left"))
    move.pop("direction")
    assert not refinements(result, instruction)


def test_spout_needs_visible_horizontal_section(monkeypatch):
    monkeypatch.setattr(doors, "_lever", lambda c: (np.array([0.69, 0.0, 0.25]), 0.46))
    with pytest.raises(ValueError, match="spout_not_visible"):
        doors._spout(np.empty((0, 3)))
    points = np.array([[x, 0.06, 0.43] for x in np.linspace(0.54, 0.61, 25)])
    point, angle = doors._spout(points)
    assert np.allclose(point, [0.69, 0.06, 0.40]) and angle == 0
    with pytest.raises(ValueError, match="oblique"):
        doors._spout(np.vstack((points, points + [0, 0.061, 0])))
    with pytest.raises(ValueError):
        list(doors.spout_arc(point, "center"))


def test_occluded_lever_needs_a_single_elevated_pipe():
    pipe = np.array([[x, -0.33, 0.51] for x in np.linspace(0.53, 0.69, 80)])
    position, angle = doors._spout(pipe)
    assert angle == 0.0 and np.allclose(position, [0.70, -0.33, 0.491], atol=0.006)
    for second in (pipe + [0.0, 0.5, 0.0], pipe + [0.0, 0.2, 0.04]):
        with pytest.raises(ValueError, match="ambiguous_spout"):
            doors._spout(np.vstack((pipe, second)))
