import numpy as np
import pytest

pytest.importorskip("pybullet")

from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv


def test_closing_width_reserves_contact_margin_and_restores_physical_state(monkeypatch):
    with CausalDualFrankaEnv() as env:
        env.reset()
        supervisor = env.supervisor
        robot = env.world.robots["left"]
        supervisor.set_allowed_contact("left", "block_0")
        actual_query = env.world.p.getClosestPoints
        actual_object = env.entity_state("block_0").pose_wxyz.copy()
        q_before = env.robot_state("left").qpos.copy()
        width_before = robot.gripper_width()
        # A planar target contacts one fingertip at 79 mm opening. A normal
        # four millimetre close would penetrate 1.5 mm before dynamics.
        contact_width = width_before - 0.001

        def closest(body_a, body_b, **kwargs):
            if body_a != robot.body_id or body_b != env.world.object_body_id("block_0"):
                return actual_query(body_a, body_b, **kwargs)
            point = [0] * 14
            point[3] = robot.fingertip_link_ids[0]
            states = env.world.p.getJointStates(
                robot.body_id, robot.finger_joint_ids, physicsClientId=kwargs["physicsClientId"]
            )
            point[8] = min(0.0, (sum(state[0] for state in states) - contact_width) / 2)
            return [point]

        monkeypatch.setattr(env.world.p, "getClosestPoints", closest)
        start = {name: item.gripper_width() for name, item in env.world.robots.items()}
        targets = {"left": 0.0, "right": start["right"]}
        limited = supervisor._limit_widths(targets, start)
        assert limited["left"] > start["left"] - 0.004
        assert limited["left"] >= contact_width - env.config.allowed_finger_penetration_m
        assert limited["right"] == start["right"]
        assert env.config.allowed_finger_penetration_m == 0.002
        np.testing.assert_array_equal(env.robot_state("left").qpos, q_before)
        np.testing.assert_array_equal(env.entity_state("block_0").pose_wxyz, actual_object)
        assert robot.gripper_width() == width_before
        assert env.world.control_step == 0

        # A legal existing 1.5 mm contact must never turn a semantic close
        # request into unsolicited opening: that can lose support during
        # loaded motion. Hold the measured width; the coupled trajectory
        # gate independently decides whether the complete motion is safe.
        robot.reset(q_before, width_m=0.05)
        env.world.query_world()  # Synchronize this explicit fixture-only pose reset.
        start["left"] = robot.gripper_width()
        contact_width = start["left"] + 0.003
        held = supervisor._limit_widths(targets, start)
        assert held["left"] == start["left"]
        assert held["right"] == start["right"]
