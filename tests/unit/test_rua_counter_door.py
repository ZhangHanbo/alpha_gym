"""A legal pull needs a current rail, a compatible hinge and a supported grip."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.benchmarks.robocasa365 import dataset_horizon
from alpha_gym.data_engine.harness.adapters import kitchen_counter_door as door
from alpha_gym.data_engine.harness.adapters import kitchen_doors
from alpha_gym.data_engine.harness.adapters.mobile import Mobile
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.tamp import plan, refinements
from alpha_gym.data_engine.privileged import kitchen_counter_door as expert
from alpha_gym.data_engine.privileged import kitchen_doors as teacher
from alpha_gym.data_engine.rua.context import annotate
from alpha_gym.data_engine.rua.schema import _receipt

TEXT = "Open the toaster oven door."
TASK = "OpenToasterOvenDoor"


def reading(**updates):
    return dict(
        dict(
            status="success",
            frame="robot_base",
            method="counter_rail_rgbd_v1",
            position=[0.34, -0.082, 0.496],
            pivot=[0.38, -0.081, 0.263],
            travel_rad=1.471,
        ),
        **updates,
    )


def test_public_program_and_exact_tamp_witness(monkeypatch):
    receipt = reading()
    bar, hinge = receipt["position"], receipt["pivot"]
    phases = list(door.path(hinge, bar, receipt["travel_rad"]))
    delta = door.translation(bar)
    assert public_goal(TEXT, "robocasa365") == door.OPEN
    assert kitchen_doors.request(TEXT + " Set the timer.") is None
    for profile in door.METHODS:
        candidates = list(programs(door.OPEN, profile, registry("robocasa365", profile, {}), {}))
        assert [c.calls for c in candidates] == [door.PATH]
    assert len(phases) + 3 == len(door.PATH)
    assert sum(p.steps for p in phases) + 8 * 9 <= dataset_horizon(TASK)
    assert np.allclose(
        np.linalg.norm([np.subtract(phase.position, hinge) for phase in phases[2:]], axis=1),
        np.linalg.norm(np.subtract(phases[2].position, hinge)),
    )
    move = dict(
        operator="pull_handle",
        fixture="toaster_oven",
        object="toaster_oven_kitchen_door_joint",
        base_delta_m=delta,
        geometry=dict(handle=bar, predicted_angles=[p.joint_position for p in phases]),
        controls=[dict(name=p.name, closed=p.closed, hold=p.hold) for p in phases],
    )
    monkeypatch.setattr(teacher, "candidates", lambda *args: [dict(moves=[move])])
    env = SimpleNamespace(
        case=SimpleNamespace(task_id=TASK, env_id="robocasa365"), observe=lambda: dict(instruction=TEXT)
    )
    result = plan(env, dict(instruction=TEXT), {})
    assert result["refinement"][0]["effect"] == door.OPEN
    assert "pull_handle" in str(result["symbolic"])
    assert not refinements(result, "Open the oven door.")
    assert not expert.consistent(dict(move, object="oven_unit_door_joint"))
    assert not expert.consistent(dict(move, controls=move["controls"][:-1]))
    assert not expert.consistent(dict(move, base_delta_m=[0, 0]))
    move["geometry"]["predicted_angles"][-1] = 0.0
    assert not refinements(result, TEXT)


@pytest.mark.parametrize(
    "changes",
    [
        dict(frame="world"),
        dict(method="horizontal_handle_v1"),
        dict(travel_rad=np.inf),
        dict(status="failed"),
        dict(pivot=[0.42, False, 0.23]),
        dict(pivot=[0.32, -0.082, 0.263]),
        dict(position=[0.34, -0.082, 0.36]),
        dict(position=[0.34, -0.082, 0.48, 0]),
        dict(task_id=TASK),
    ],
)
def test_forbid_impossible_or_private_measurements(changes):
    _receipt("robocasa365", reading(), 0)
    with pytest.raises(ValueError):
        _receipt("robocasa365", reading(**changes), 0)
    with pytest.raises(ValueError):
        _receipt("libero_pro", reading(), 0)


def test_move_authorization_and_rationales_use_last_visible_handle(monkeypatch):
    applied = []
    ctx = SimpleNamespace(
        env_id="robocasa365", profile="robot_rgbd", obs=dict(instruction=TEXT), step=applied.append
    )
    adapter = Mobile(ctx)
    monkeypatch.setattr(kitchen_doors, "locate", lambda *args, **kwargs: reading())
    dx, dy = door.translation(reading()["position"])
    args = dict(dx=dx, dy=dy, dyaw=0.0)
    assert adapter.execute("move_base", **args)["status"] == "refused"
    observed = adapter.execute("locate", query=door.QUERY)
    assert adapter.execute("move_base", **args)["status"] == "success" and applied
    assert adapter.execute("move_base", **args)["status"] == "refused"
    first = dict(tool="locate", arguments=dict(query=door.QUERY))
    assert "rail" in annotate(TEXT, [first], None)["rationale"]
    label = annotate(TEXT, [dict(tool="move_base", arguments=args)], dict(action=first, receipt=observed))
    assert label["evidence"]["pivot"] == observed["pivot"]
    assert "swing" in label["rationale"]


@pytest.mark.parametrize(
    "error,expected", [("drop", 7), ("missing", 7), ("stale", 3), ("different", 3), ("ok", 15)]
)
def test_reject_unverified_transfer(error, expected):
    calls = []

    def step(tool, **kwargs):
        calls.append(tool)
        if tool == "locate":
            r = reading()
            if len(calls) > 1 and error != "stale":
                dx, dy = door.translation(r["position"])
                for key in ("position", "pivot"):
                    r[key] = np.subtract(r[key], [dx, dy, 0]).tolist()
                if error == "different":
                    r["travel_rad"] = 1.35
            return r
        if error == "missing":
            return dict(status="success")
        return dict(status="success", gripper_width_m=0 if error == "drop" else 0.018)

    assert door.perform(SimpleNamespace(call=step)) == "uncertain"
    assert tuple(calls) == door.PATH[:expected]
