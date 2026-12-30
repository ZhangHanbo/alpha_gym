"""Native preflight, public drawer estimates and versioned supervision."""

from itertools import product
from types import SimpleNamespace
from xml.etree.ElementTree import XML

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import kitchen_rgb, mobile_kitchen, restock_order
from alpha_gym.data_engine.rua import context
from alpha_gym.data_engine.rua.schema import _receipt
from alpha_gym.data_engine.tasks import restock


def _appliance(r, anchor, x, y=(-0.38, 0.38), z=(0.02, 1.6)):
    bounds = np.array(list(product(x, y, z)))
    return SimpleNamespace(get_bbox_points=lambda: anchor + r.apply(bounds))


@pytest.mark.parametrize("angle", [0, -np.pi / 2, np.pi / 2])
def test_rear_appliance_clearance_moves_stand_only_within_post_limit(angle):
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation.from_euler("z", angle)
    origin = np.array([2.0, 0.25, 0.0])
    anchor = origin + rotation.apply(restock.STANDOFF)
    fixtures = {
        "fridge_center": _appliance(rotation, anchor, (-1.2, -0.425)),
        "fridge_shelf": _appliance(rotation, anchor, (-0.52, -0.10), z=(1.2, 1.6)),
        "fridge_housing_1": _appliance(rotation, anchor, (-0.9, -0.03)),
        "fridge_lateral": _appliance(rotation, anchor, (-0.96, -0.126), y=(0.145, 0.945)),
    }
    k = SimpleNamespace(
        drawer_side="left",
        drawer=SimpleNamespace(rot=angle - np.pi / 2),
        init_robot_base_pos_anchor=origin.copy(),
        init_robot_base_ori_anchor=[0, 0, angle],
        fixtures=fixtures,
    )
    doc = XML(restock._augment("<mujoco><worldbody/></mujoco>", k))
    board = doc.find("./worldbody/body[@name='service_board']")
    pos = np.fromstring(board.get("pos"), sep=" ")
    np.testing.assert_allclose(
        rotation.inv().apply(k.init_robot_base_pos_anchor - anchor), [0.125, 0, 0], atol=1e-8
    )
    expected = np.array(restock.ANCHOR) * [1, -1, 1] + [0.08, 0, 0]
    np.testing.assert_allclose(rotation.inv().apply(pos - anchor), expected, atol=1e-8)
    fixtures["fridge_center"] = _appliance(rotation, anchor, (-0.95, -0.126))
    with pytest.raises(restock.TrainingLayoutError, match="rear appliance"):
        restock._base_advance(fixtures, anchor, rotation)


def test_microwave_casing_and_slide_goal_use_native_dimensions():
    identity = pytest.importorskip("scipy.spatial.transform").Rotation.identity()
    center = np.zeros(3)
    cabinet = _appliance(identity, center, (0.12, 0.58), z=(-0.01, 0.42))
    assert restock._appliance_offset({"microwave_1": cabinet}, center, identity) == pytest.approx(0.134)
    assert restock._appliance_offset({"microwave_housing_1": cabinet}, center, identity) == 0.0
    slide = SimpleNamespace(range=(-0.60, 0))
    assert restock._drawer_goal(SimpleNamespace(size=[0.5, 0.6, 0.4]), slide) == pytest.approx(-0.0165)
    for value in (0, -0.5, np.inf, np.nan, 30):
        with pytest.raises(ValueError, match="drawer travel"):
            restock._drawer_goal(SimpleNamespace(size=(1, value)), slide)


@pytest.mark.parametrize(
    "enabled,gap,clash", [(1, -0.002, True), (1, -0.000001, False), (1, 0.01, False), (0, -0.01, False)]
)
def test_welded_stand_checks_collidable_geometry_without_dynamic_contacts(enabled, gap, clash):
    mj = pytest.importorskip("mujoco")
    model = mj.MjModel.from_xml_string(f"""
        <mujoco><worldbody>
            <body name="service_board">
                <geom name="service_post" type="cylinder" size=".035 .45" pos="0 0 .45"/>
                <geom name="service_surface" type="box" size=".16 .20 .01" pos="0 0 .91"/>
            </body>
            <body name="cabinet">
                <geom type="box" size=".05 .06 .3" pos="{0.085 + gap} 0 .4"
                    contype="{enabled}" conaffinity="{enabled}"/>
            </body>
            <body name="spice0"><geom type="sphere" size=".03" pos="0 0 .92"/></body>
        </worldbody></mujoco>""")
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    assert data.ncon == 0
    args = model, data, model.body("service_board").id, [model.body("spice0").id]
    if clash:
        with pytest.raises(restock.TrainingLayoutError, match="service_post intersects cabinet"):
            restock._check_stand(*args)
    else:
        restock._check_stand(*args)


def test_near_rgb_uses_a_second_lip_pair_only_when_packing_and_far_pair_is_missing(monkeypatch):
    bands = []

    def response(image, side, packing, front=False, *, near=False):
        bands.append((near, front))
        x = np.arange(0.10, 0.80, 0.002)
        y = np.arange(0.22, 0.66, 0.004)
        grad = np.zeros((len(y), len(x)))
        if near:
            for p in [0.30] if front else [0.46, 0.498]:
                grad[:, np.argmin(abs(x - p))] = 19
        return x, y, grad

    monkeypatch.setattr(kitchen_rgb, "_response", response)
    views = (None, None)
    instruction = "Close the left drawer."
    with pytest.raises(ValueError, match="missing_counter_lip"):
        kitchen_rgb.drawer(views, instruction, False)
    assert bands == [(False, False)]
    bands.clear()
    result = kitchen_rgb.drawer(views, instruction, True)
    assert bands == [(False, False), (True, False), (True, True)]
    assert result["method"] == "rgb_projected_near_edges_v1"
    _receipt("robocasa365", result, 10)
    with pytest.raises(ValueError):
        _receipt("libero_classic", result, 10)
    for bad in (
        {"front": 0.40},
        {"back": 0.575},
        {"contact_y": 0.60},
        {"width": 0.22},
        {"width": np.nan},
        {"center": True},
        {"center": 0.69},
    ):
        with pytest.raises(ValueError):
            _receipt("robocasa365", {**result, "drawer": {**result["drawer"], **bad}}, 10)
    for bad in ({"height": 0.23}, {"status": "uncertain"}, {"frame": "world"}, {"viewpoint": [0, 0, 0]}):
        with pytest.raises(ValueError):
            _receipt("robocasa365", {**result, **bad}, 10)


def test_near_rgb_cannot_overrule_an_ambiguous_visible_face(monkeypatch):
    def ambiguous(image, side, packing, *, near=False):
        assert not near
        raise ValueError("drawer_ambiguous")

    monkeypatch.setattr(kitchen_rgb, "_drawer_edges", ambiguous)
    with pytest.raises(ValueError, match="drawer_ambiguous"):
        kitchen_rgb.drawer((None, None), "Close the left drawer.", True)


def test_rgb_and_depth_push_must_share_a_safe_interval():
    for invalid in [0.1, float("nan"), 1.0]:
        with pytest.raises(ValueError, match="drawer_ambiguous"):
            restock_order.push_interval(0.4, invalid)
    estimate = dict(back=0.59, center=0.49, width=0.35, contact_y=0.43)
    hint = dict(back=0.60, center=0.50, width=0.35, contact_y=0.44)
    mobile_kitchen._match_panel(estimate, hint, 1)
    assert estimate["contact_y"] == pytest.approx(0.44)
    for other in ({"back": 0.55}, {"contact_y": 0.51}, {"center": 0.32}, {"width": 0.52}):
        with pytest.raises(ValueError, match="drawer_geometry_conflict"):
            mobile_kitchen._match_panel(estimate.copy(), {**hint, **other}, 1)
    with pytest.raises(ValueError, match="drawer_geometry_conflict"):
        mobile_kitchen._match_panel(dict(estimate, width=0.22), dict(hint, center=0.47, width=0.22), 1)


def test_causal_label_preserves_old_request_but_does_not_claim_unobserved_closure():
    request = restock_order.ORDER + "Close the left drawer."
    close = [dict(tool="close", arguments={})]
    old = context.annotate(request, close, None, version=context.V8)
    assert "check its displacement" in old["rationale"]
    new = context.annotate(request, close, None)
    assert "cannot confirm closure" in new["rationale"]
    assert "hand clear" in new["plan"][-1]
    clear = [dict(tool="move_to_pose", arguments=dict(position=list(restock_order.CLEAR_POSITION)))]
    last = dict(action=dict(tool="carry", arguments={}), receipt=dict(status="success", station="far"))
    assert "last jar" in context.annotate(request, clear, last)["rationale"]
    assert "last jar" not in context.annotate(request, clear, None)["rationale"]
    assert "last jar" not in context.annotate(request, clear, last, version=context.V8)["rationale"]


@pytest.mark.parametrize("side", (1, -1))
def test_reach_clearance_transitions_respect_the_visible_panel(side):
    for rgb in (True, False):
        inner = 0.35 if rgb else 0.31
        for back, value in [(0.435, inner), (0.62, 0.44), (0.71, inner)]:
            y = restock_order.push_reach(side, back, rgb=rgb)
            assert y == pytest.approx(value if side == 1 else -0.455)
        assert restock_order.push_reach(-1, 0.73, rgb=rgb) == pytest.approx(-0.36)
        for x in (0.49, 0.55, 0.65, 0.71):
            values = [restock_order.push_reach(side, x + d, rgb=rgb) for d in (-1e-8, 1e-8)]
            assert abs(values[0] - values[1]) < 1e-6


@pytest.mark.parametrize("angle", [-np.pi / 2, 0, np.pi / 2])
def test_private_approach_uses_the_board_frame_and_keeps_joint_travel(angle):
    from alpha_gym.data_engine.privileged import mobile

    transform = pytest.importorskip("scipy.spatial.transform").Rotation.from_euler("z", angle)
    entry = SimpleNamespace(id=0)
    model = SimpleNamespace(
        jnt_qposadr=[0],
        jnt_range=np.array([[-0.6, 0.0]]),
        joint=lambda _: entry,
        geom=lambda _: entry,
        body=lambda _: entry,
        geom_size=np.array([[0.3, 0.015, 0.12]]),
    )
    data = SimpleNamespace(
        xaxis=transform.apply([[1.0, 0.0, 0.0]]),
        site_xmat=np.array([transform.as_matrix()]),
        geom_xpos=transform.apply([[0.4, 0.45, 0.78]]),
        xpos=transform.apply([[0, 0, 0], [0.38, -0.05, 0.98]]),
    )
    mj = SimpleNamespace(mj_name2id=lambda *_: 1, mjtObj=SimpleNamespace(mjOBJ_BODY=1))
    arm = SimpleNamespace(model=model, data=data, site=0, home=[-0.27], mj=mj)
    native = SimpleNamespace(drawer=SimpleNamespace(name="drawer", depth=0.6))
    plan = next(mobile._plans(arm, native, "closed", above_board=True))
    source = transform.inv().apply(plan[2])
    assert 0.45 < source[1] + 0.05 < 0.52
    assert source[2] == pytest.approx(0.832)
    assert plan[-1]["end_m"] == pytest.approx(-0.008)
    assert all(-0.27 <= stage[2] <= -0.008 + 1e-9 for stage in plan[4])
    # The native parent has no board and keeps its original pose proposals.
    mj.mj_name2id = lambda *_: -1
    parent = next(mobile._plans(arm, native, "closed"))
    assert parent[2][2] == pytest.approx(0.82)
    assert parent[-1]["end_m"] == pytest.approx(-0.005)


def test_early_feedback_and_unconfirmed_effect_remain_distinct():
    moves = []

    def call(name, **args):
        if name == "locate":
            return dict(
                status="success",
                height=0.22,
                drawer=dict(front=0.345, back=0.62, center=0.45, contact_y=0.44),
            )
        assert name == "move_to_pose"
        moves.append(args)
        return {"status": "success"}

    ctx = SimpleNamespace(obs={"instruction": restock_order.ORDER + "Close the left drawer."}, call=call)
    assert mobile_kitchen.perform(ctx, "close") == dict(status="uncertain", reason="effect_not_confirmed")
    assert moves[0]["position"][0] == pytest.approx(0.385)
    assert moves[-1]["gentle_push"] and moves[-1]["pitch"] == pytest.approx(-0.84)
    assert all("gentle_push" not in x for x in moves[:-1])
