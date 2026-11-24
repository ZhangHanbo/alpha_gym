"""Local native IK must keep one control budget and avoid branch-switching lifts."""

import numpy as np
import pytest

pytest.importorskip("pybullet")

from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv
from alpha_gym.benchmarks.causal_dual_franka.errors import ExpertFailure
from alpha_gym.benchmarks.causal_dual_franka.motion import PoseMotionController


def controller(env):
    return PoseMotionController(
        env,
        capture=lambda _: None,
        set_phase=lambda _: None,
        task_getter=lambda: None,
        object_pose=lambda: np.zeros(7),
        handover_strategy="table",
    )


def test_local_native_lift_keeps_pose_and_uses_current_ik_branch(monkeypatch):
    with CausalDualFrankaEnv() as env:
        env.reset()
        robot = env.world.robots["left"]
        initial = robot.ee_pose_wxyz()
        target = initial[:3] + [0.0, 0.0, 0.035]
        original = robot.solve_ik
        calls = []

        def solve(position, orientation, **kwargs):
            calls.append((position.copy(), robot.ee_pose_wxyz().copy(), kwargs.copy()))
            return original(position, orientation, **kwargs)

        monkeypatch.setattr(robot, "solve_ik", solve)
        motion = controller(env)
        motion.move_to(
            "left",
            target,
            initial[3:],
            width_m=0.08,
            phase="local_lift",
            timeout=80,
            position_tolerance_m=0.001,
            fixed_joint_servo=True,
            synchronize_joints=True,
            joint_rate_scale=0.60,
            cartesian_waypoint_step_m=0.002,
        )
        actual = robot.ee_pose_wxyz()
        assert calls and all(call[2] == {"local_only": True} for call in calls)
        assert max(np.linalg.norm(p - state[:3]) for p, state, _ in calls) <= 0.002 + 1e-12
        assert min(state[2] for _, state, _ in calls) >= initial[2] - 0.0002
        assert np.linalg.norm(actual[:2] - initial[:2]) < 0.0005
        assert np.linalg.norm(actual[:3] - target) <= 0.001


def test_waypoints_share_timeout_instead_of_allocating_one_per_subgoal():
    with CausalDualFrankaEnv() as env:
        env.reset()
        pose = env.world.robots["left"].ee_pose_wxyz()
        initial_step = env.world.control_step
        with pytest.raises(ExpertFailure, match="TRACKING_TIMEOUT"):
            controller(env).move_to(
                "left",
                pose[:3] + [0.0, 0.0, 0.1],
                pose[3:],
                width_m=0.08,
                phase="local_budget",
                timeout=3,
                fixed_joint_servo=True,
                synchronize_joints=True,
                joint_rate_scale=0.60,
                cartesian_waypoint_step_m=0.002,
            )
        assert env.world.control_step - initial_step == 3


@pytest.mark.parametrize("step,fixed", [(0.003, True), (0.0, True), (0.002, False)])
def test_waypoint_mode_rejects_unsafe_configuration(step, fixed):
    with CausalDualFrankaEnv() as env:
        env.reset()
        pose = env.world.robots["left"].ee_pose_wxyz()
        with pytest.raises(ValueError, match="local Cartesian waypoints"):
            controller(env).move_to(
                "left",
                pose[:3],
                pose[3:],
                width_m=0.08,
                phase="invalid",
                fixed_joint_servo=fixed,
                cartesian_waypoint_step_m=step,
            )
        assert env.world.control_step == 0
