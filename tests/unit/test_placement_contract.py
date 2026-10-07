import numpy as np
import pytest

from alpha_gym.benchmarks.placement import PlacementCriteria, PlacementTracker, placement_checks


def valid(**changes):
    args = dict(
        pose=np.array([0.0, 0.0, 0.025, 1.0, 0, 0, 0]),
        linear_velocity=np.zeros(3),
        angular_velocity=np.zeros(3),
        half_extent_m=0.025,
        target=np.array([0.0, 0.0, 0.025]),
        xy_tolerance_m=0.04,
        support_force_n=1.0,
        robot_contact_force_n=0.0,
        criteria=PlacementCriteria(),
    )
    args.update(changes)
    return placement_checks(**args)


@pytest.mark.parametrize(
    "change",
    [
        dict(pose=np.array([0, 0, -1, 1, 0, 0, 0.0])),
        dict(pose=np.array([0, 0, 0.08, 1, 0, 0, 0.0])),
        dict(robot_contact_force_n=0.5),
        dict(support_force_n=0.0),
        dict(linear_velocity=np.array([0.03, 0, 0])),
        dict(angular_velocity=np.array([0, 0, 0.3])),
        dict(pose=np.full(7, np.nan)),
    ],
)
def test_bad_placements_never_succeed(change):
    assert not all(valid(**change).values())


def test_success_requires_distinct_consecutive_stable_observations():
    tracker = PlacementTracker(PlacementCriteria(stable_steps=5))
    assert all(valid().values())
    for _ in range(20):
        tracker.update(1, valid())
    assert not tracker.success
    for step in range(2, 5):
        tracker.update(step, valid())
    assert not tracker.success
    tracker.update(5, valid())
    assert tracker.success
    tracker.update(6, valid(robot_contact_force_n=1.0))
    assert not tracker.success
