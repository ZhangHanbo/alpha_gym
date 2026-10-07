from types import SimpleNamespace

import pytest

from alpha_gym.simulations.pybullet.collision import CollisionMonitor
from alpha_gym.simulations.pybullet.config import DualFrankaConfig


@pytest.mark.parametrize(
    "link,depth,expected", [(9, -0.001, 0), (9, -0.003, 1), (8, -0.021, 1), (10, -0.04, 1)]
)
def test_finger_tolerance_is_bounded_and_palm_not_exempt(link, depth, expected):
    # PyBullet contact tuple, including an unrelated supported object contact.
    point = (0, 1, 3, link, -1, (0, 0, 0), (0, 0, 0), (0, 0, 1), depth, 2.0)
    world = SimpleNamespace(
        config=DualFrankaConfig(),
        client=0,
        table_id=4,
        robots={
            "left": SimpleNamespace(name="left", body_id=1, fingertip_link_ids=(9, 10)),
            "right": SimpleNamespace(name="right", body_id=2, fingertip_link_ids=(9, 10)),
        },
        p=SimpleNamespace(getContactPoints=lambda **_: [point]),
        object_body_id=lambda _: 3,
    )
    metrics = CollisionMonitor(world, {"left": "block", "right": "block"}).measure()
    assert metrics["minimum_all_contact_distance_m"] == depth
    assert metrics["violating_contact_count"] == expected
    if link in (9, 10):
        assert metrics["minimum_allowed_contact_distance_m"] == depth


def test_grasp_stability_counts_physical_ticks_not_reads():
    from alpha_gym.simulations.pybullet.grasp import GraspTracker

    contacts = [
        (0, 1, 3, 9, -1, (), (), (1, 0, 0), -0.001, 1.0),
        (0, 1, 3, 10, -1, (), (), (-1, 0, 0), -0.001, 1.0),
    ]
    robot = SimpleNamespace(body_id=1, fingertip_link_ids=(9, 10), gripper_width=lambda: 0.05)
    world = SimpleNamespace(
        physics_step=0,
        robot_names=("left",),
        robots={"left": robot},
        object_body_id=lambda _: 3,
        contact_points=lambda **_: contacts,
        entity_state=lambda _: SimpleNamespace(pose_wxyz=[0, 0, 0.03, 1, 0, 0, 0]),
    )
    tracker = GraspTracker(world, stable_physics_steps=24)
    for _ in range(100):
        assert tracker.update("left", "block").state == "CANDIDATE"
    for tick in range(1, 23):
        world.physics_step = tick
        assert tracker.update("left", "block").state == "CANDIDATE"
    world.physics_step = 23
    assert tracker.update("left", "block").state == "STABLE"
    world.physics_step = 100  # An unobserved gap cannot count as continuous contact.
    assert tracker.update("left", "block").state == "CANDIDATE"


@pytest.mark.parametrize("link,expected", [(-1, False), (3, False), (8, True), (9, True)])
def test_waypoint_fallback_requires_hand_contact_with_the_task_object(link, expected):
    from alpha_gym.benchmarks.causal_dual_franka.motion import PoseMotionController

    def contacts(**kwargs):
        assert kwargs["bodyA"] == 1 and kwargs["bodyB"] == 3
        return [(0, 1, 3, link, -1, (), (), (), -0.001, 1.0)]

    motion = object.__new__(PoseMotionController)
    motion.task_getter = lambda: SimpleNamespace(object_name="target")
    motion.env = SimpleNamespace(
        world=SimpleNamespace(
            robots={
                "left": SimpleNamespace(body_id=1, fingertip_link_ids=(9, 10), link_index={"panda_hand": 8})
            },
            p=SimpleNamespace(getContactPoints=contacts),
            object_body_id=lambda _: 3,
            client=0,
        )
    )
    assert motion.has_contact("left") == expected
