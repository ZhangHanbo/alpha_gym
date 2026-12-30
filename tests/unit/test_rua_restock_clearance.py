"""Before reset, reserve space for the packing stand. After reset, rely on images."""

from itertools import product
from types import SimpleNamespace
from xml.etree.ElementTree import XML

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import mobile_kitchen
from alpha_gym.data_engine.harness.adapters.restock_order import ORDER
from alpha_gym.data_engine.tasks import restock


def appliance(origin, rotation, front, *, offset=0.0):
    box = np.array(list(product((front, front + 0.80), (offset - 0.42, offset + 0.42), (-0.977, 0.78))))
    points = origin + rotation.apply(box)
    return SimpleNamespace(get_bbox_points=lambda: points.copy())


@pytest.mark.parametrize("side,theta", [("left", 0.0), ("right", np.pi / 2), ("right", -np.pi / 2)])
def test_standoff_is_resolved_before_compilation_and_keeps_the_jars_on_the_board(side, theta):
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation.from_euler("z", theta)
    initial = np.array([2.45, -1.15, 0])
    sign = 1 if side == "right" else -1
    anchor = initial + rotation.apply(np.array(restock.STANDOFF) * [1, -sign, 1])
    nominal = anchor + rotation.apply(np.array(restock.ANCHOR) * [1, sign, 1])
    fixtures = dict(
        fridge_main=appliance(nominal, rotation, 0.08), fridge_housing_main=appliance(nominal, rotation, -0.2)
    )
    kitchen = SimpleNamespace(
        init_robot_base_pos_anchor=initial.copy(),
        init_robot_base_ori_anchor=[0.0, 0.0, theta],
        drawer=SimpleNamespace(rot=theta - np.pi / 2),
        drawer_side=side,
        fixtures=fixtures,
    )
    doc = XML(restock._augment("<mujoco><worldbody/></mujoco>", kitchen))

    def world(name):
        return np.fromstring(doc.find(f"worldbody/body[@name='{name}']").get("pos"), sep=" ")

    board = world("service_board")
    np.testing.assert_allclose(rotation.inv().apply(board - nominal), [-0.174, 0.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(
        rotation.inv().apply(kitchen.init_robot_base_pos_anchor - anchor),
        [-0.174, -sign * 0.09, 0.0],
        atol=1e-7,
    )
    for i, pair in enumerate(restock.SUPPLY):
        np.testing.assert_allclose(
            rotation.inv().apply(world(f"spice{i}") - board), [*pair, 0.034], atol=1e-7
        )
    assert len(doc.findall("worldbody/body/joint[@type='free']")) == 3


def test_far_refrigerator_keeps_nominal_placement_but_unreachable_or_unknown_bounds_fail():
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation.identity()
    center = np.array([1.0, 2.0, 0.977])
    assert restock._appliance_offset({"fridge": appliance(center, rotation, 0.36)}, center, rotation) == 0
    assert (
        restock._appliance_offset({"fridge": appliance(center, rotation, 0.04, offset=1.4)}, center, rotation)
        == 0
    )
    with pytest.raises(restock.TrainingLayoutError, match="workspace"):
        restock._appliance_offset({"fridge": appliance(center, rotation, 0.04)}, center, rotation)
    for bad in [np.full((8, 3), np.nan), np.zeros((3, 8))]:
        with pytest.raises(ValueError, match="bounds"):
            restock._appliance_offset(
                {"fridge": SimpleNamespace(get_bbox_points=lambda: bad)}, center, rotation
            )


def test_reach_is_bounded_by_seen_drawer_on_long_approach():
    moves = []

    def call(tool, **args):
        if tool == "locate":
            return dict(
                status="success",
                height=0.22,
                drawer=dict(front=0.575, back=0.799, center=-0.43, contact_y=-0.36),
            )
        assert tool == "move_to_pose"
        moves.append(args["position"])
        return dict(status="success")

    ctx = SimpleNamespace(call=call, obs={"instruction": ORDER + "Close the right drawer."})
    assert mobile_kitchen.perform(ctx, "close") == dict(status="uncertain", reason="effect_not_confirmed")
    assert len(moves) == 4
    np.testing.assert_allclose(moves[0], [0.615, -0.36, 0.40])
    # A start pose closer to the base cannot truncate the required push.
    assert moves[-1][0] > 0.799
