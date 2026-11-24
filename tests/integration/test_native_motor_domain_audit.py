import numpy as np
import pytest

pytest.importorskip("pybullet")
from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv
from alpha_gym.benchmarks.causal_dual_franka_composition.dataset import (
    _native_joint_domain,
    audit_motor_parameter_domain,
)
from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import composition_sim_config
from alpha_gym.simulations.controllers import JOINT_POSITION


def test_declared_motor_domain_matches_loaded_engine_and_rejects_original_hold():
    lower, upper, velocity = _native_joint_domain()
    with CausalDualFrankaEnv(config=composition_sim_config()) as env:
        robot = env.world.robots["right"]
        np.testing.assert_array_equal(lower, robot.lower_limits)
        np.testing.assert_array_equal(upper, robot.upper_limits)
        np.testing.assert_array_equal(velocity, robot.max_velocities)
    q = np.repeat(((lower + upper) / 2)[None, :], 2, axis=0)
    q[1, 6] = upper[6] + 1.0147318540987271e-9
    motor = np.zeros((1, 2, 9))
    motor[0, :, :7] = q
    motor[:, :, 7] = 0.08
    motor[:, :, 8] = 20.0
    arrays = dict(
        executed_action=motor.reshape(1, 18),
        executed_action_contract=np.asarray([JOINT_POSITION]),
        arm_qpos=np.asarray([q, q]),
        native_command_fixed_point=np.ones(1, dtype=np.bool_),
    )
    with pytest.raises(AssertionError, match="joint or one-tick"):
        audit_motor_parameter_domain(arrays)
    motor[0, 1, 6] = upper[6]
    assert audit_motor_parameter_domain(arrays)["passed"]
    motor[0, 0, 0] = q[0, 0] + 2 * composition_sim_config().joint_speed_fraction * velocity[0] / 20
    with pytest.raises(AssertionError, match="joint or one-tick"):
        audit_motor_parameter_domain(arrays)
    motor[0, 0, 0] = q[0, 0]
    arrays["native_command_fixed_point"][0] = False
    with pytest.raises(AssertionError, match="verified native-filter fixed point"):
        audit_motor_parameter_domain(arrays)
