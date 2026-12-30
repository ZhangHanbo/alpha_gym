"""Placement should teach public tool decisions, including feedback on a failed step."""

from types import SimpleNamespace

import pytest

from alpha_gym.data_engine.execution.public import Context
from alpha_gym.data_engine.harness.adapters.libero import PLATE_PATH
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.privileged.kitchen_doors import _joint, drawer_joint
from alpha_gym.data_engine.rua.context import ANNOTATION, V4, annotate

BOWL = "pick up the black bowl next to the cookie and place it on the plate"


@pytest.mark.parametrize("profile", ["robot_rgbd", "benchmark_rgb"])
@pytest.mark.parametrize("failure", [0, 1, 2, 5, 7])
def test_plate_decisions_are_real_turns_and_fail_closed(monkeypatch, profile, failure):
    events = []
    ctx = Context(
        events.append,
        dict(instruction=BOWL),
        env_id="libero_pro",
        profile=profile,
        models={},
        horizon=220,
        record_turns=True,
    )
    goal = public_goal(BOWL, ctx.env_id)
    program = next(programs(goal, profile, ctx.specs, {}))
    assert goal == "placed" and program.calls == PLATE_PATH
    calls = []

    def invoke(name, args):
        calls.append(name)
        if len(calls) == failure:
            return dict(status="failed", reason="pose_not_reached")
        if name == "locate":
            if args["query"] == "bowl":
                return dict(status="success", position=[0, 0.2, 0.92], relation="near_cookie")
            assert args["query"] == "plate"
            return dict(status="success", position=[0.1, -0.2, 0.83])
        return dict(status="success", measurements={"gripper_width_m": 0.025})

    monkeypatch.setattr(ctx, "_invoke", invoke)
    assert ctx.run(program) == ("failed" if failure else "uncertain")
    assert calls == list(PLATE_PATH[: failure or None])
    begins = [e[1] for e in events if e[0] == "begin"]
    turns = [e[1] for e in events if e[0] == "decision"]
    assert len(begins) == len(turns) == len(calls)
    for i, (start, turn) in enumerate(zip(begins, turns, strict=True)):
        assert start["caller"] == "agent" and start["parent_call_id"] is None
        assert start["sources"]["prior_receipts"] == i
        assert turn == [dict(tool=calls[i], arguments=start["arguments"])]


def test_bowl_explanation_uses_only_last_public_return_and_preserves_v4():
    action = dict(tool="set_gripper", arguments={"grip": "closed"})
    step = dict(tool="move_to_pose", arguments=dict(grip="closed", position=[0, 0, 1.1]))
    before = dict(action=action, receipt=dict(status="success", measurements={"gripper_width_m": 0.01}))
    target = annotate(BOWL, [step], before)
    assert target["source"] == ANNOTATION and "Lift" in target["rationale"]
    assert target["evidence"]["measurements"] == before["receipt"]["measurements"]
    old = annotate(BOWL, [step], before, version=V4)
    assert old["source"] == V4 and old["rationale"] != target["rationale"]
    failed = annotate(BOWL, [step], dict(action=action, receipt=dict(status="failed")))
    assert "failed" in failed["rationale"]


def test_teacher_binds_the_upstream_fridge_rack_not_the_first_joint():
    names = ["unit_fridge_drawer0_joint", "unit_fridge_drawer1_joint"]
    assert drawer_joint(names) == drawer_joint(list(reversed(names))) == names[1]
    assert drawer_joint([]) is None
    assert drawer_joint(["unit_freezer_drawer1_joint"]) is None
    assert drawer_joint([names[0], "peer_fridge_drawer1_joint"]) is None
    assert drawer_joint(names * 2) is None

    def lookup(compartment, drawer_rack_index=None):
        assert compartment == "fridge"
        return [names[1]] if drawer_rack_index == -1 else names

    fridge = SimpleNamespace(name="unit", _get_drawer_joints=lookup)
    backend = SimpleNamespace(
        _native=SimpleNamespace(unwrapped=SimpleNamespace(env=SimpleNamespace(init_robot_base_ref=fridge)))
    )
    arm = SimpleNamespace(model=SimpleNamespace(joint=lambda name: SimpleNamespace(id=names.index(name))))
    assert _joint(backend, arm, "fridge_drawer0_joint") == 1
    fridge._get_drawer_joints = lambda **kw: names
    assert _joint(backend, arm, "fridge_drawer0_joint") is None
