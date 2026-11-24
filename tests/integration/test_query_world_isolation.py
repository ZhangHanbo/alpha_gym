import numpy as np
import pytest

pytest.importorskip("pybullet")

from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv
from alpha_gym.simulations.controllers import JOINT_POSITION
from alpha_gym.simulations.runtime_v2 import ActionCommand


def test_ik_collision_and_gripper_queries_never_reset_live_client(monkeypatch):
    with CausalDualFrankaEnv() as env:
        env.reset()
        original = env.world.p.resetJointState
        reset_clients = []

        def reset(*args, **kwargs):
            reset_clients.append(kwargs["physicsClientId"])
            assert kwargs["physicsClientId"] != env.world.client
            return original(*args, **kwargs)

        monkeypatch.setattr(env.world.p, "resetJointState", reset)
        robot = env.world.robots["left"]
        pose = robot.ee_pose_wxyz()
        assert robot.solve_ik(pose[:3], pose[3:]).valid
        start = {name: instance.arm_qpos() for name, instance in env.world.robots.items()}
        env.supervisor.trajectory_is_safe(start, start)
        env.supervisor.set_allowed_contact("left", "block_0")
        widths = {name: instance.gripper_width() for name, instance in env.world.robots.items()}
        env.supervisor._limit_widths({"left": 0.0, "right": widths["right"]}, widths)
        assert reset_clients
        assert env.world.control_step == 0
        assert env.world.p.getNumConstraints(physicsClientId=env.world.client) == 2


def test_extra_speculative_queries_do_not_change_next_physical_rollout():
    with CausalDualFrankaEnv() as first, CausalDualFrankaEnv() as second:
        first.reset()
        second.reset()
        pose = first.world.robots["left"].ee_pose_wxyz()
        start = {name: robot.arm_qpos() for name, robot in first.world.robots.items()}
        for _ in range(3):
            first.world.robots["left"].solve_ik(pose[:3], pose[3:])
            first.supervisor.trajectory_is_safe(start, start)
        for _ in range(3):
            values = np.concatenate(
                [np.r_[first.world.robots[name].arm_qpos(), 0.08, 20.0] for name in first.robot_names]
            )
            command = ActionCommand(values, JOINT_POSITION, "joint")
            first.step(command)
            second.step(command)
            for name in first.robot_names:
                np.testing.assert_array_equal(first.robot_state(name).qpos, second.robot_state(name).qpos)
            for name in first.world.object_names:
                np.testing.assert_array_equal(
                    first.entity_state(name).pose_wxyz, second.entity_state(name).pose_wxyz
                )
