"""Joint servo references stay bounded even after solver limit overshoot."""

import numpy as np
import pytest

from alpha_gym.simulations.controllers import (
    JointPositionController,
    JointTarget,
    JointVelocityController,
)


def test_position_reference_saturates_and_recovers_small_solver_overshoot():
    position = np.array([1.000001, 0, 0, 0, 0, 0, 0])
    result = JointPositionController().limit(
        JointTarget("position", np.full(7, 3.0), 0.04, 7.0),
        position=position,
        lower=np.full(7, -1.0),
        upper=np.ones(7),
        max_velocity=np.full(7, 0.2),
        dt=0.05,
    )
    np.testing.assert_allclose(result.values, [1, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01])
    assert result.width_m == 0.04 and result.force_n == 7.0


@pytest.mark.parametrize("position", [-1.1, 1.1])
@pytest.mark.parametrize("requested", [-10.0, 0.0, 10.0])
def test_velocity_overshoot_never_forces_excess_speed_or_outward_travel(position, requested):
    result = JointVelocityController().limit(
        JointTarget("velocity", np.full(7, requested), 0.04, 7.0),
        position=np.full(7, position),
        lower=np.full(7, -1.0),
        upper=np.ones(7),
        max_velocity=np.full(7, 0.2),
        dt=0.05,
    )
    assert np.all(abs(result.values) <= 0.2)
    assert np.all(result.values * position <= 0)


@pytest.mark.parametrize("synchronize", [False, True])
def test_feasible_position_goal_preserves_original_float64_bytes(synchronize):
    position = np.full(7, 0.01)
    desired = np.full(7, np.pi * 1e-6)
    assert not np.array_equal(position + (desired - position), desired)
    result = JointPositionController(synchronize=synchronize).limit(
        JointTarget("position", desired, 0.04, 7.0),
        position=position,
        lower=np.full(7, -1.0),
        upper=np.ones(7),
        max_velocity=np.ones(7),
        dt=0.05,
    )
    np.testing.assert_array_equal(result.values, desired)
