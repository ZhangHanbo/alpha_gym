"""Adversarial contract checks use real Bullet, including actual velocity servos."""

import numpy as np
import pytest

from alpha_gym.benchmarks.causal_dual_franka import (
    CausalDualFrankaEnv,
    ClosedLoopDualFrankaExpert,
    make_scene_spec,
)
from alpha_gym.benchmarks.causal_dual_franka.acceptance_video import _direct_instruction
from alpha_gym.benchmarks.causal_dual_franka.env import EpisodeBoundaryError
from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import TraceRecorder
from alpha_gym.simulations.controllers import JOINT_POSITION, JOINT_VELOCITY, JointTarget, joint_command
from alpha_gym.simulations.pybullet.action import hold_action
from alpha_gym.simulations.pybullet.config import DualFrankaConfig


def command(env, mode, delta=0.0, force=3.0):
    targets = {}
    for name in env.robot_names:
        values = env.robot_state(name).qpos.copy() if mode == "position" else np.zeros(7)
        if name == "left":
            values[0] += delta
        targets[name] = JointTarget(mode, values, 0.08, force)
    return joint_command(targets)


@pytest.mark.parametrize("mode", ["position", "velocity"])
def test_actual_motor_control_moves_and_has_exact_command_labels(mode):
    with CausalDualFrankaEnv(scene=make_scene_spec(0)) as env:
        env.reset()
        initial = env.robot_state("left").qpos.copy()
        recorder = TraceRecorder(env)
        for _ in range(10):
            result = env.step(command(env, mode, 0.005 if mode == "position" else 0.1))
            assert not result.info["safety_violation"]
            assert result.info["supervisor"]["accepted"]
        arrays = recorder.arrays()
        recorder.close()
        assert env.robot_state("left").qpos[0] > initial[0] + 0.015
        if mode == "velocity":
            assert env.robot_state("left").qvel[0] == pytest.approx(0.1, abs=0.02)
        contract = JOINT_POSITION if mode == "position" else JOINT_VELOCITY
        assert set(arrays["executed_action_contract"]) == {contract}
        assert arrays["executed_action"].shape == (10, 18)
        assert arrays["proprioception"].shape == (11, 16)
        np.testing.assert_array_equal(
            arrays["executed_action"][-1], result.info["supervisor"]["motor_command"]
        )
        assert arrays["executed_action"][-1, 8] == 3.0
        assert arrays["realized_cartesian_motion"].shape == (10, 14)


def test_budget_applies_to_expert_and_both_control_modes():
    with CausalDualFrankaEnv(scene=make_scene_spec(4), config=DualFrankaConfig(max_control_steps=1)) as env:
        env.reset()
        result = ClosedLoopDualFrankaExpert(env).run(_direct_instruction(env.scene, 0, 2))
        assert not result.success and result.failure_code == "TIME_LIMIT"
        assert result.control_steps == env.world.control_step == 1
        for mode in ("position", "velocity"):
            with pytest.raises(EpisodeBoundaryError, match="TIME_LIMIT"):
                env.step(command(env, mode))
        assert env.world.control_step == 1
        env.reset()
        assert env.step(command(env, "velocity")).truncated


def test_ik_exception_restores_joint_position_and_velocity(monkeypatch):
    with CausalDualFrankaEnv(scene=make_scene_spec(0)) as env:
        env.reset()
        robot = env.world.robots["left"]
        q = robot.arm_qpos().copy()
        for joint, position in zip(robot.arm_joint_ids, q, strict=True):
            env.world.p.resetJointState(robot.body_id, joint, position, 0.3, physicsClientId=env.world.client)
        original = env.world.p.calculateInverseKinematics

        def failure(*args, **kwargs):
            original(*args, **kwargs)
            raise RuntimeError("injected IK failure")

        monkeypatch.setattr(env.world.p, "calculateInverseKinematics", failure)
        pose = robot.ee_pose_wxyz()
        with pytest.raises(RuntimeError, match="injected"):
            robot.solve_ik(pose[:3] + [0.01, 0, 0], pose[3:])
        np.testing.assert_array_equal(robot.arm_qpos(), q)
        np.testing.assert_allclose(robot.state().qvel, 0.3, atol=1e-12)


def test_unsafe_physics_is_latched_and_cannot_resume(monkeypatch):
    with CausalDualFrankaEnv(scene=make_scene_spec(0)) as env:
        env.reset()
        original = env.supervisor.collisions.measure
        calls = []

        def transient():
            metrics = original()
            calls.append(1)
            if len(calls) == 3:
                metrics["minimum_all_contact_distance_m"] = -0.03
                metrics["minimum_forbidden_distance_m"] = -0.03
                metrics["violating_contact_count"] = 1.0
            return metrics

        monkeypatch.setattr(env.supervisor.collisions, "measure", transient)
        result = env.step(hold_action())
        assert len(calls) == 12
        assert result.terminated and not result.info["success"]
        assert result.info["contact_metrics"]["violating_physics_steps"] == 1
        assert result.info["minimum_forbidden_distance_m"] == -0.03
        state = env.get_state()
        env.reset()
        env.set_state(state)
        with pytest.raises(EpisodeBoundaryError, match="SAFETY_VIOLATION"):
            env.step(hold_action())


def test_joint_input_failure_is_atomic():
    with CausalDualFrankaEnv(scene=make_scene_spec(0)) as env:
        env.reset()
        with pytest.raises(ValueError):
            env.step(command(env, "position", force=41))
        assert env.world.control_step == 0


def test_position_limit_is_reported_and_executed_label_is_bounded():
    with CausalDualFrankaEnv(scene=make_scene_spec(0)) as env:
        env.reset()
        result = env.step(command(env, "position", 100.0))
        robot = env.world.robots["left"]
        motor = result.info["supervisor"]["motor_command"][:7]
        assert "JOINT_LIMIT_CLIPPED" in env.event_log[-1]["safety_codes"]
        assert np.all(motor >= robot.lower_limits)
        assert np.all(motor <= robot.upper_limits)
        assert result.info["supervisor"]["requested_action"][0] > robot.upper_limits[0]


def test_recorded_motor_actions_replay_in_the_same_engine():
    states = []
    with CausalDualFrankaEnv(scene=make_scene_spec(7)) as env:
        env.reset()
        recorder = TraceRecorder(env)
        for _ in range(15):
            env.step(command(env, "position", 0.005))
            states.append(env.robot_state("left").qpos.copy())
        arrays = recorder.arrays()
        recorder.close()
    from alpha_gym.simulations.runtime_v2 import ActionCommand

    with CausalDualFrankaEnv(scene=make_scene_spec(7)) as env:
        env.reset()
        for index, values in enumerate(arrays["executed_action"]):
            env.step(ActionCommand(values, str(arrays["executed_action_contract"][index]), "joint"))
            np.testing.assert_allclose(env.robot_state("left").qpos, states[index], atol=1e-9, rtol=0)


def test_policy_evaluation_never_supplies_oracle_state():
    from alpha_gym.benchmarks.causal_dual_franka.evaluation import evaluate_policy
    from alpha_gym.benchmarks.causal_dual_franka.programs import make_cross_table_task

    with CausalDualFrankaEnv(scene=make_scene_spec(3), config=DualFrankaConfig(max_control_steps=1)) as env:

        class SpyPolicy:
            def act(self, observation):
                assert set(observation) == {"images", "proprio", "language"}
                assert observation["proprio"].shape == (16,)
                assert len(observation["images"]) == 3
                return command(env, "velocity")

        outcome = evaluate_policy(
            env, make_cross_table_task(env.scene), SpyPolicy(), action_contract=JOINT_VELOCITY
        )
        assert outcome["truncated"] and not outcome["success"] and outcome["control_steps"] == 1


def test_released_placement_can_succeed_exactly_at_time_limit():
    from dataclasses import replace

    from alpha_gym.benchmarks.causal_dual_franka.programs import make_cross_table_task

    with CausalDualFrankaEnv(scene=make_scene_spec(0), config=DualFrankaConfig(max_control_steps=5)) as env:
        env.reset()
        task = make_cross_table_task(env.scene)
        # An already correctly placed object still needs five physical observations.
        task = replace(task, target_position=env.entity_state(task.object_name).pose_wxyz[:3].copy())
        env.set_task(task)
        for i in range(5):
            result = env.step(command(env, "velocity"))
            assert result.info["success"] == (i == 4)
        assert result.terminated and result.truncated
        for _ in range(20):
            assert env._success()
        with pytest.raises(EpisodeBoundaryError, match="EPISODE_COMPLETE"):
            env.step(command(env, "velocity"))
        assert env.world.control_step == 5
