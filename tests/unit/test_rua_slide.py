"""Pull and slide have different kinematics and distinct TAMP effects."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.benchmarks.robocasa365 import dataset_horizon
from alpha_gym.data_engine.harness.adapters import kitchen_doors as doors
from alpha_gym.data_engine.harness.adapters import kitchen_slide as slide
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.tamp import plan, refinements
from alpha_gym.data_engine.privileged import kitchen_doors as teacher
from alpha_gym.data_engine.rua.context import plan as describe
from alpha_gym.data_engine.rua.coverage import bindings
from alpha_gym.data_engine.rua.schema import _receipt

TEXT = "Fully close the fridge drawer."
TASK = "CloseFridgeDrawer"


def panel(x=0.093, sign=-1, z=0.27, width=0.22):
    y, height = np.meshgrid(np.linspace(0.12, 0.12 + width, 47) * sign, np.linspace(z - 0.183, z, 42))
    return np.stack([np.full_like(y, x), y, height], axis=-1).reshape(-1, 3)


def test_drawer_is_a_slide_with_a_signed_effect(monkeypatch):
    effect, joint, fixture = teacher.TASKS[TASK]
    assert effect == slide.CLOSE == public_goal(TEXT, "robocasa365")
    assert bindings("robocasa365/" + TASK) == (slide.CLOSE, ["robot_rgbd"])
    assert "straight" in " ".join(describe(TEXT))
    move = dict(operator="slide_drawer", fixture=fixture, object="unit_" + joint)
    monkeypatch.setattr(teacher, "candidates", lambda *args: [dict(moves=[move])])
    env = SimpleNamespace(case=SimpleNamespace(task_id=TASK, env_id="robocasa365"))
    result = plan(env, dict(instruction=TEXT), {})
    assert result["refinement"][0]["effect"] == effect
    assert "slide_drawer" in str(result["symbolic"])
    assert not refinements(result, TEXT.replace("close", "open"))
    move["operator"] = "sweep_hinge"
    assert not refinements(result, TEXT)


@pytest.mark.parametrize("top,sign", [(0.225, 1), (0.225, -1), (0.318, -1), (0.346, 1)])
def test_estimate_and_control_respect_protocol_and_native_limit(top, sign):
    measured = slide.estimate(panel(sign=sign, z=top))
    _receipt("robocasa365", measured, 0)
    assert measured["position"][1] * sign > 0.1
    calls = []

    def invoke(tool, **kwargs):
        calls.append((tool, kwargs))
        if tool == "locate":
            assert kwargs == {"query": slide.QUERY}
            return measured
        return dict(status="success", position=kwargs["position"])

    (program,) = programs(slide.CLOSE, "robot_rgbd", registry("robocasa365", "robot_rgbd"), {})
    assert doors.close(SimpleNamespace(call=invoke), slide.CLOSE) == "uncertain"
    assert tuple(command[0] for command in calls) == program.calls
    actions = [kwargs for _, kwargs in calls[1:]]
    assert all(a["closed"] and 0 < a["steps"] <= 80 for a in actions)
    assert sum(a["steps"] for a in actions) <= dataset_horizon(TASK)
    assert actions[1]["position"][2] > top
    assert actions[2]["position"][0] < measured["position"][0]
    if sign < 0:
        assert actions[2]["pitch"] > 0 and abs(measured["position"][1]) <= 0.24
        assert abs(actions[0]["position"][1]) < abs(actions[1]["position"][1])
    pushes = np.array([a["position"] for a in actions[3:]])
    assert np.all(np.diff(pushes[:, 0]) > 0) and np.all(np.diff(pushes[:, 1:], axis=0) == 0)
    with pytest.raises(ValueError):
        _receipt("robocasa365", dict(measured, opening_m=0.421), 0)
    with pytest.raises(ValueError):
        _receipt("robocasa365", dict(measured, position=[float("nan"), 0.2, 0.15]), 0)


def test_touch_supported_part_of_a_transparent_lip():
    surface = panel(z=0.239)
    lip = surface[surface[:, 2] > 0.164]
    measured = slide.estimate(lip)
    assert lip[:, 2].min() < measured["position"][2] < lip[:, 2].max()
    with pytest.raises(ValueError):
        slide.estimate(lip[lip[:, 2] > 0.20])


def test_reject_occlusion_and_opposing_panels():
    for points in (
        panel(width=0.03),
        panel(x=0.38),
        panel()[:25],
        np.vstack((panel(), panel(x=0.175, sign=1))),
    ):
        with pytest.raises(ValueError):
            slide.estimate(points)
    assert slide.perform(None, dict(method="unknown")) == "refused"


def test_abort_a_blocked_sweep():
    calls = []

    def blocked(tool, **kwargs):
        calls.append(tool)
        return dict(
            status="failed", reason="pose_not_reached", position_error_m=0.081, rotation_error_rad=0.03
        )

    assert slide.perform(SimpleNamespace(call=blocked), slide.estimate(panel())) == "failed"
    assert calls == ["move_to_pose"]


@pytest.mark.parametrize("top,sign", [(0.222, -1), (0.282, 1), (0.318, -1)])
def test_open_requires_new_measurement_after_repositioning(top, sign):
    from alpha_gym.data_engine.harness.adapters.mobile import Mobile

    instruction = "Fully open the fridge drawer."
    assert bindings("robocasa365/OpenFridgeDrawer") == (slide.OPEN, ["robot_rgbd"])
    assert public_goal(instruction, "robocasa365") == slide.OPEN
    assert "pinch" in " ".join(describe(instruction)).lower()
    measurements = slide.estimate(panel(x=0.418, sign=sign, z=top), opening=True)
    _receipt("robocasa365", measurements, 0)
    with pytest.raises(ValueError):
        _receipt("robocasa365", dict(measurements, method="drawer_face_v1"), 0)
    with pytest.raises(ValueError):
        _receipt("robocasa365", dict(measurements, opening_m=0.23), 0)

    commands = []
    calls = []
    ctx = SimpleNamespace(profile="robot_rgbd", env_id="robocasa365", step=commands.append)
    adapter = Mobile(ctx)

    def invoke(tool, **kwargs):
        calls.append((tool, kwargs))
        if tool == "move_base":
            return adapter.execute(tool, **kwargs)
        if tool == "locate":
            assert kwargs == dict(query=slide.RIM)
            assert len(commands) == 8
            return measurements
        return dict(status="success", gripper_width_m=0.023, position=kwargs["position"])

    ctx.call = invoke
    specs = registry(ctx.env_id, ctx.profile)
    (program,) = programs(slide.OPEN, ctx.profile, specs, {})
    assert not list(
        programs(slide.OPEN, ctx.profile, {n: s for n, s in specs.items() if n != "move_base"}, {})
    )
    assert doors.close(ctx, slide.OPEN) == "uncertain"
    assert tuple(k for k, _ in calls) == program.calls
    movement = np.asarray(commands)
    assert movement.shape == (8, 12)
    assert np.all(movement[:4, 7] < 0) and np.all(movement[4:, 7] == 0)
    assert np.all(movement[:, 11] == 1) and np.count_nonzero(movement) == 12
    phases = [arg for _, arg in calls[2:]]
    assert len(commands) + sum(k["steps"] for k in phases) <= dataset_horizon("OpenFridgeDrawer")
    assert all(not s["closed"] for s in phases[:4])
    assert phases[4]["closed"] and phases[4]["settle"]
    pull = np.array([s["position"] for s in phases[4:]])
    assert (np.diff(pull[:, 0]) < 0).all() and (np.diff(pull[:, 1:], axis=0) == 0).all()
    assert adapter.execute("move_base", dx=0.0, dy=0.1, dyaw=0.0)["status"] == "refused"
    assert len(commands) == 8


def test_refuse_empty_pinch_and_failed_repositioning():
    visible = slide.estimate(panel(x=0.40, z=0.26), opening=True)
    calls = []

    def invoke(tool, **args):
        calls.append(tool)
        return dict(status="success", gripper_width_m=0.002)

    assert slide.pull(SimpleNamespace(call=invoke), visible) == "uncertain"
    assert len(calls) == 5
    calls.clear()

    def blocked(tool, **args):
        calls.append(tool)
        return dict(status="failed")

    assert doors.close(SimpleNamespace(call=blocked), slide.OPEN) == "failed"
    assert calls == ["move_base"]


def test_same_drawer_cannot_be_certified_in_opposite_direction(monkeypatch):
    instruction = "Fully open the fridge drawer."
    effect, joint, fixture = teacher.TASKS["OpenFridgeDrawer"]
    move = dict(
        operator="slide_drawer", fixture=fixture, object="unit_" + joint, base_retreat_m=slide.RETREAT
    )
    monkeypatch.setattr(teacher, "candidates", lambda *args: [dict(moves=[move])])
    env = SimpleNamespace(case=SimpleNamespace(task_id="OpenFridgeDrawer", env_id="robocasa365"))
    result = plan(env, dict(instruction=instruction), {})
    assert result["refinement"][0]["effect"] == effect
    assert not refinements(result, TEXT)
    move.pop("base_retreat_m")
    assert not refinements(result, instruction)


def test_shift_to_gain_clearance_does_not_reverse_a_push(monkeypatch):
    effect, joint, fixture = teacher.TASKS[TASK]
    move = dict(
        operator="slide_drawer",
        fixture=fixture,
        object="unit_" + joint,
        base_retreat_m=slide.RETREAT,
        controls=[dict(name="approach"), dict(name="push")],
    )
    monkeypatch.setattr(teacher, "candidates", lambda *args: [dict(moves=[move])])
    env = SimpleNamespace(case=SimpleNamespace(task_id=TASK, env_id="robocasa365"))
    result = plan(env, dict(instruction=TEXT), {})
    assert result["refinement"][0]["effect"] == effect
    move["controls"][-1]["name"] = "pull"
    assert not refinements(result, TEXT)


def test_split_panel_front_excludes_other_rack():
    from alpha_gym.data_engine.privileged.kitchen_slide import _front

    centers = [[0.08, 0.0, 0.12], [0.08, 0.0, 0.28], [0.04, 0, 0.41]]
    model = SimpleNamespace(
        geom_contype=np.ones(3),
        geom_conaffinity=np.ones(3),
        geom_bodyid=np.array([7, 7, 8]),
        jnt_bodyid=[7],
        geom_aabb=np.array(
            [[0, 0, 0, 0.004, 0.30, 0.065], [0, 0, 0, 0.004, 0.30, 0.012], [0, 0, 0, 0.023, 0.3, 0.175]]
        ),
    )
    data = SimpleNamespace(geom_xpos=np.array(centers), geom_xmat=np.tile(np.eye(3), (3, 1, 1)))
    base = SimpleNamespace(
        inv=lambda: SimpleNamespace(apply=lambda point: point, as_matrix=lambda: np.eye(3))
    )
    lo, hi = _front(SimpleNamespace(model=model, data=data), base, np.zeros(3), 0)
    np.testing.assert_allclose(lo, [0.076, -0.30, 0.055])
    np.testing.assert_allclose(hi, [0.084, 0.30, 0.292])


@pytest.mark.parametrize("outcome", [[], [{"moves": []}]])
def test_close_restores_unshifted_arm_before_fallback(monkeypatch, outcome):
    from alpha_gym.data_engine.privileged import kitchen_slide as planner

    state = np.array([0.27, 0.0, 0.0])
    model = SimpleNamespace(
        njnt=3,
        jnt_range=[[0.0, 0.35]],
        jnt_qposadr=[0, 1, 2],
        joint=lambda k: SimpleNamespace(name="drawer" if k == 0 else f"gripper0_{k}"),
    )
    refreshed = []
    arm = SimpleNamespace(
        model=model,
        home=state.copy(),
        data=SimpleNamespace(qpos=state.copy()),
        mj=SimpleNamespace(mj_fwdPosition=lambda m, d: refreshed.append(d.qpos.copy())),
    )

    def shift(arm, *args):
        arm.home[1] = 0.2
        arm.data.qpos[:] = 0.5
        return outcome

    monkeypatch.setattr(
        planner, "_front", lambda *args: (np.array([0.1, -0.3, 0.05]), np.array([0.13, 0.3, 0.28]))
    )
    monkeypatch.setattr(planner, "_shifted_close", shift)
    monkeypatch.setattr(planner, "_contacts", lambda *args: ())
    actual = planner.proposals(arm, 0, None, None, [-1, 0, 0], "fridge_drawer")
    assert actual == outcome
    np.testing.assert_array_equal(arm.home, state)
    np.testing.assert_array_equal(arm.data.qpos, state)
    np.testing.assert_array_equal(refreshed, [state])
