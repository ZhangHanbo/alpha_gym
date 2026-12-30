"""Registration, checked approach and braking for the packing extension only."""

from types import SimpleNamespace
from xml.etree.ElementTree import XML

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import mobile_kitchen
from alpha_gym.data_engine.privileged import mobile, restock
from alpha_gym.data_engine.rua.schema import _receipt
from alpha_gym.data_engine.tasks import restock as scene

PARKED = """
<worldbody>
  <body name="robot0_base" pos="10 10 0" quat="0.70710678 0 0 0.70710678">
    <body><joint name="mobilebase0_joint_mobile_forward"/></body>
  </body>
  <body name="other" pos="1 2 3"/>
</worldbody>
"""


def island():
    return SimpleNamespace(
        drawer=SimpleNamespace(width=0.6, depth=0.6, pos=np.array([1.8, -2.3, 0.75]), rot=np.pi),
        init_robot_base_pos_anchor=np.array([1.4, -2.4, 0.0]),
        init_robot_base_ori_anchor=[0.0, 0.0, 0.0],
        check_fxtr_contact=lambda position: False,
        _point_outside_scene=lambda position: False,
    )


@pytest.mark.parametrize("sign", [-1, 1])
def test_island_alignment_turns_the_parked_frame_with_the_reset_anchor_once(sign):
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    tree, kitchen = XML(PARKED), island()
    scene._face_drawer(tree, kitchen, sign)
    expected = [1.8 + 0.5 * sign, -1.7, 0.0]
    np.testing.assert_allclose(kitchen.init_robot_base_pos_anchor, expected)
    assert kitchen.init_robot_base_ori_anchor[2] == pytest.approx(1.5 * np.pi)
    base, other = tree.findall("body")
    assert base.get("pos") == "10 10 0" and other.get("pos") == "1 2 3"
    quat = np.fromstring(base.get("quat"), sep=" ")
    np.testing.assert_allclose(rotation.from_quat(np.roll(quat, -1)).as_matrix(), np.eye(3), atol=1e-7)
    scene._face_drawer(tree, kitchen, sign)
    np.testing.assert_allclose(kitchen.init_robot_base_pos_anchor, expected)


@pytest.mark.parametrize("condition", ["outside", "collision", "frame", "nan"])
def test_unavailable_drawer_alignment_does_not_partially_patch_the_scene(condition):
    pytest.importorskip("scipy.spatial.transform")
    tree, kitchen = XML(PARKED), island()
    if condition == "collision":
        kitchen.check_fxtr_contact = lambda position: True
    elif condition == "outside":
        kitchen._point_outside_scene = lambda position: True
    elif condition == "nan":
        kitchen.drawer.rot = float("nan")
    else:
        tree[0].set("name", "unexpected")
    quat = tree[0].get("quat")
    with pytest.raises(scene.TrainingLayoutError):
        scene._face_drawer(tree, kitchen, 1)
    assert tree[0].get("quat") == quat
    np.testing.assert_array_equal(kitchen.init_robot_base_pos_anchor, [1.4, -2.4, 0])
    assert kitchen.init_robot_base_ori_anchor[2] == 0


def test_dogleg_is_one_extra_ik_waypoint_without_an_extra_push_or_early_slide():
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
        xaxis=np.array([[1.0, 0.0, 0.0]]),
        site_xmat=np.array([np.eye(3)]),
        geom_xpos=np.array([[0.4, 0.5, 0.78]]),
        xpos=np.zeros((2, 3)),
    )
    mj = SimpleNamespace(mj_name2id=lambda *_: 1, mjtObj=SimpleNamespace(mjOBJ_BODY=1))
    arm = SimpleNamespace(model=model, data=data, site=0, home=[-0.27], mj=mj)
    native = SimpleNamespace(drawer=SimpleNamespace(name="drawer", depth=0.6))
    straight = next(mobile._plans(arm, native, "closed"))
    alternate = next(mobile._plans(arm, native, "closed", above_board=True))
    assert straight[-1]["descent_waypoint"] == 1 and alternate[-1]["descent_waypoint"] == 2
    before, after = straight[4], alternate[4]
    assert (len(before), len(after)) == (8, 9)
    np.testing.assert_allclose(after[0][0] - after[2][0], [0.21, 0, 0.29])
    np.testing.assert_allclose(after[1][0] - after[2][0], [0, 0, 0.142])
    assert all(point[2] == -0.27 for point in after[:4])
    for original, checked in zip(before[1:], after[2:], strict=True):
        for x, y in zip(original, checked, strict=True):
            np.testing.assert_array_equal(x, y)


def test_no_checked_detour_falls_back_to_checked_candidates_only(monkeypatch):
    attempts = []

    def candidates(env, world, goal, *, above_board=False):
        attempts.append((goal, above_board))
        return []

    monkeypatch.setattr(restock, "candidates", candidates)
    assert not restock._closing(None, {})
    assert attempts == [("closed", True), ("closed", False)]


def test_slide_rate_only_damps_the_terminal_expert_push():
    cmd = np.linspace(0.85, -0.7, 12, dtype=np.float32)
    poses = []
    for gap, rate in [(0.07, 0.14), (0.03, 0.01), (0.03, 0.14)]:
        action = cmd.copy()
        restock._damp_contact(action, gap, rate)
        np.testing.assert_array_equal(action[1:3], cmd[1:3])
        np.testing.assert_array_equal(action[6:], cmd[6:])
        poses.append(action)
    np.testing.assert_array_equal(poses[0], cmd)
    assert -0.061 < poses[2][0] < poses[1][0] < cmd[0]
    assert np.max(np.abs(poses[1][3:6])) < 0.096


@pytest.mark.parametrize(
    "distance,brake,limit", [(0.16, True, 0.85), (0.12, False, 0.85), (0.12, True, 0.32515)]
)
def test_public_braking_uses_the_measured_hand_and_target_alone(distance, brake, limit):
    pytest.importorskip("scipy.spatial.transform")
    history = []
    ctx = SimpleNamespace(
        step=history.append,
        obs=dict(
            proprioception=dict(
                end_effector_position_relative=[0.4, 0.2, 0.2],
                end_effector_rotation_relative=[1, 0, 0, 0],
                gripper_qpos=[0.0, 0.0],
            )
        ),
    )
    result = mobile_kitchen.servo(
        ctx,
        position=[0.4 + distance, 0.2, 0.2],
        yaw=0.0,
        pitch=-0.84,
        closed=True,
        steps=1,
        gentle_push=brake,
    )
    assert result["status"] == "failed" and history[0][0] == pytest.approx(limit)


def test_viewpoint_is_a_bounded_uncertain_public_estimate():
    hint = dict(status="uncertain", reason="ambiguous_station_white", viewpoint=[0.3, 0.1, 0.54])
    _receipt("robocasa365", hint, 0)
    for bad in (
        {"viewpoint": [0.3, 0.1, 0.13]},
        {"status": "success"},
        {"viewpoint": [0.3, float("nan"), 0.54]},
        {"reason": "missing"},
        {"hidden": 1},
    ):
        with pytest.raises(ValueError, match="packing viewpoint"):
            _receipt("robocasa365", {**hint, **bad}, 0)
    with pytest.raises(ValueError, match="packing viewpoint"):
        _receipt("libero_classic", hint, 0)


def test_terminal_feedback_responds_to_resistance_and_brakes_after_three_ticks():
    slow, fast = mobile_kitchen._ClosingSpeed(), mobile_kitchen._ClosingSpeed()
    for step in range(3):
        assert slow.limit(0.4, 0.16) == fast.limit(0.4 + step * 0.007, 0.16) == 0.85
    assert slow.limit(0.4, 0.12) > 0.3
    assert fast.limit(0.421, 0.12) == pytest.approx(0.055)
    stalled = [slow.limit(0.4, 0.11) for _ in range(50)]
    assert stalled[0] < stalled[-1] <= 0.445
    assert slow.limit(0.39, 0.2) == 0.85


@pytest.mark.parametrize(
    ("packing", "y", "pitch"),
    [(True, -0.455, -0.94), (True, -0.36, -0.84), (True, 0.31, -0.84), (False, -0.455, -0.84)],
)
def test_tilt_only_the_long_right_hand_push(packing, y, pitch):
    from alpha_gym.data_engine.harness.adapters.restock_order import ORDER

    path = []

    def call(name, **kwargs):
        if name == "locate":
            return dict(status="success", height=0.22, drawer=dict(front=0.35, center=y, back=0.58))
        assert name == "move_to_pose"
        path.append(kwargs)
        return dict(status="success")

    ctx = SimpleNamespace(call=call, obs={"instruction": (ORDER if packing else "") + " close the drawer"})
    mobile_kitchen.perform(ctx, "close")
    assert len(path) == 4 and all(move["pitch"] == 0 for move in path[:-1])
    assert path[-1]["pitch"] == pitch
    assert path[-1].get("gentle_push", False) is packing


def _planes():
    def plane(x, z, n):
        return np.column_stack([np.full(n, x), np.linspace(-0.67, -0.25, n), np.full(n, z)])

    return np.vstack([plane(0.563, 0.16, 190), plane(0.344, 0.16, 140), plane(0.58, 0.22, 160)])


def test_secondary_depth_peak_requires_both_rgb_and_depth_support(monkeypatch):
    from alpha_gym.data_engine.harness.adapters import kitchen_rgb
    from alpha_gym.data_engine.harness.adapters.restock_order import ORDER

    view = dict(
        rgb=np.zeros((256, 256, 3), dtype=np.uint8),
        depth=None,
        intrinsics=None,
        extrinsics=None,
        frame="camera",
    )
    obs = dict(
        instruction=ORDER + " close the right drawer",
        proprioception={},
        cameras={f"robot0_agentview_{side}": view for side in ("left", "right")},
    )
    hint = dict(front=0.352, back=0.58, center=-0.46, contact_y=-0.455, width=0.4)
    estimate = dict(height=0.22, drawer=hint.copy())
    monkeypatch.setattr(mobile_kitchen, "_points", lambda *args: _planes())
    monkeypatch.setattr(mobile_kitchen, "_counter_height", lambda *_: 0.22)
    monkeypatch.setattr(kitchen_rgb, "drawer", lambda *args: estimate)
    result = mobile_kitchen.locate(obs)
    assert result["method"] == "depth_with_rgb_edge_check"
    _receipt("robocasa365", result, 10)
    for bad in (dict(width=True), dict(front=0.58), dict(contact_y=0.01), dict(back=np.nan)):
        with pytest.raises(ValueError):
            _receipt("robocasa365", dict(result, drawer=dict(result["drawer"], **bad)), 10)
    assert result["drawer"]["front"] == pytest.approx(0.345)
    assert result["drawer"]["back"] == pytest.approx(0.58)
    for bad in (
        {"width": 0.22},
        {"center": 0.46},
        {"contact_y": -0.35},
        {"front": 0.41},
        {"front": 0.565},
        {"back": np.nan},
        {"back": 0.61},
    ):
        estimate["drawer"] = dict(hint, **bad)
        assert mobile_kitchen.locate(obs)["status"] == "uncertain"
    estimate.update(height=0.25, drawer=hint)
    assert mobile_kitchen.locate(obs)["reason"] == "drawer_support_conflict"
    with pytest.raises(ValueError, match="depth_unconfirmed"):
        weak = np.delete(_planes(), np.arange(190, 250), axis=0)
        mobile_kitchen._drawer(weak, 0.22, obs["instruction"].lower(), edge_hint=hint)
    del view["rgb"]
    assert mobile_kitchen.locate(obs)["reason"] == "counter_edge_missing"
