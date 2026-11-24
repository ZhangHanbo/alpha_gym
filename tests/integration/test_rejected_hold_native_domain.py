import numpy as np
import pytest

pytest.importorskip("pybullet")
from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv
from alpha_gym.simulations.pybullet.action import ACTION_CONTRACT
from alpha_gym.simulations.runtime_v2 import ActionCommand


def test_rejected_cartesian_hold_projects_actual_motor_and_recorded_goal(monkeypatch):
    with CausalDualFrankaEnv() as env:
        env.reset()
        right = env.world.robots["right"]
        q = right.arm_qpos()
        q[6] = right.upper_limits[6] + 1.0147318540987271e-9
        right.reset(q, width_m=0.08)
        monkeypatch.setattr(env.supervisor, "_current_state_can_open", lambda: False)
        monkeypatch.setattr(env.supervisor, "_solve_at_scale", lambda *args: (None, {}, ()))
        applied = []
        original = env.world.p.setJointMotorControlArray

        def observe(body, joints, **kwargs):
            if (
                kwargs.get("physicsClientId") == env.world.client
                and body == right.body_id
                and "targetPositions" in kwargs
            ):
                applied.append(np.asarray(kwargs["targetPositions"], dtype=np.float64))
            return original(body, joints, **kwargs)

        monkeypatch.setattr(env.world.p, "setJointMotorControlArray", observe)
        values = np.zeros(14)
        values[6] = values[13] = 0.08
        result = env.step(ActionCommand(values, ACTION_CONTRACT, "world"))
        recorded = np.asarray(result.info["supervisor"]["motor_command"])[9:16]
        assert not result.info["supervisor"]["accepted"]
        assert recorded[6] == right.upper_limits[6]
        assert np.all(recorded >= right.lower_limits) and np.all(recorded <= right.upper_limits)
        np.testing.assert_array_equal(applied[-1], recorded)
        assert (
            np.max(np.abs(recorded - q))
            <= env.config.joint_speed_fraction * right.max_velocities.max() / env.config.physics.control_hz
        )


def test_scaled_native_candidate_is_projected_before_collision_gate(monkeypatch):
    from alpha_gym.simulations.controllers import JointTarget, joint_command

    with CausalDualFrankaEnv() as env:
        env.reset()
        right = env.world.robots["right"]
        q = right.arm_qpos()
        q[6] = right.upper_limits[6] + 1.0147318540987271e-9
        right.reset(q, width_m=0.08)
        targets = {
            name: JointTarget("position", robot.arm_qpos(), 0.08, 20.0)
            for name, robot in env.world.robots.items()
        }
        left = targets["left"]
        values = left.values.copy()
        values[0] += 0.001
        targets["left"] = JointTarget("position", values, 0.08, 20.0)
        candidates = []
        shadow_candidates = []

        def collision(start, candidate, **kwargs):
            output = candidates if env.supervisor.world is env.world else shadow_candidates
            output.append({n: v.copy() for n, v in candidate.items()})
            return output is shadow_candidates or len(candidates) > 1, ()

        monkeypatch.setattr(env.supervisor, "_trajectory_is_safe", collision)
        result = env.step(joint_command(targets))
        assert result.info["supervisor"]["executed_scale"] == 0.5
        assert len(candidates) == 2
        assert len(shadow_candidates) == 1
        assert all(candidate["right"][6] == right.upper_limits[6] for candidate in candidates)
        assert all(candidate["right"][6] == right.upper_limits[6] for candidate in shadow_candidates)
        assert result.info["supervisor"]["native_fixed_point_verified"] is True
        assert result.info["supervisor"]["motor_command"][15] == right.upper_limits[6]


def test_large_measured_limit_excursion_cannot_force_over_speed_recovery():
    with CausalDualFrankaEnv() as env:
        env.reset()
        robot = env.world.robots["right"]
        measured = robot.arm_qpos()
        step = env.config.joint_speed_fraction * robot.max_velocities / env.config.physics.control_hz
        measured[6] = robot.upper_limits[6] + 2 * step[6]
        with pytest.raises(RuntimeError, match="one-tick recovery"):
            env.supervisor._legal_position_candidate("right", measured, robot.home_qpos)
        with pytest.raises(RuntimeError, match="one-tick recovery"):
            env.supervisor._legal_hold_position("right", measured)
