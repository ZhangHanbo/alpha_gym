"""Recorded wide-IK-tolerance counterexample needs a continuous precise branch."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pybullet")

from alpha_gym.benchmarks.causal_dual_franka import (
    CausalDualFrankaEnv,
    ClosedLoopDualFrankaExpert,
)
from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import composition_sim_config
from alpha_gym.benchmarks.causal_dual_franka_composition.scene import make_composition_scene


def test_broad_valid_but_wrong_wrist_branch_is_rejected_without_changing_live_state(monkeypatch):
    fixture = json.loads((Path(__file__).parents[1] / "fixtures/recorded_ingress_branch16.json").read_text())
    scene = make_composition_scene(fixture["scene_seed"])
    with CausalDualFrankaEnv(scene=scene.runtime_scene, config=composition_sim_config()) as env:
        env.reset()
        expert = ClosedLoopDualFrankaExpert(env, handover_strategy="table")
        before = {name: (robot.arm_qpos(), robot.arm_qvel()) for name, robot in env.world.robots.items()}
        initial_steps = (env.world.control_step, env.world.physics_step)
        original = env.world.p.resetJointState

        def reset(*args, **kwargs):
            assert kwargs["physicsClientId"] != env.world.client
            return original(*args, **kwargs)

        monkeypatch.setattr(env.world.p, "resetJointState", reset)
        grasp = np.asarray(fixture["grasp_position"])
        pregrasp = grasp.copy()
        pregrasp[2] = 0.2044
        high = pregrasp.copy()
        high[2] = 0.30
        with env.supervisor.query_context() as query:
            robot = query.robots["left"]
            robot.reset(np.asarray(fixture["failed_q"]), width_m=0.08)
            for key, expected in (("bad_quarter_turns", False), ("good_quarter_turns", True)):
                orientation = expert.orientation_for(
                    "left", fixture["object_yaw"] + fixture[key] * math.pi / 2.0
                )
                solution = robot.solve_ik(grasp, orientation, exhaustive=True)
                assert solution.valid
                path = expert._continuous_grasp_ingress("left", orientation, solution, grasp, pregrasp, high)
                if expected:
                    assert path is not None
                    assert path["minimum_joint_margin_rad"] > 0.0
                    assert path["lift_height_validated_m"] == 0.11
                    positions = np.asarray([position for position, _ in path["path"]])
                    assert np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1)) <= 0.002 + 1e-12
                else:
                    assert solution.orientation_error_rad > 0.01
                    assert path is None
        for name, robot in env.world.robots.items():
            np.testing.assert_array_equal(robot.arm_qpos(), before[name][0])
            np.testing.assert_array_equal(robot.arm_qvel(), before[name][1])
        assert (env.world.control_step, env.world.physics_step) == initial_steps


def test_precise_multistart_does_not_stop_at_a_coarsely_valid_wrong_branch():
    fixture = json.loads((Path(__file__).parents[1] / "fixtures/recorded_ingress_branch16.json").read_text())
    scene = make_composition_scene(fixture["scene_seed"])
    with CausalDualFrankaEnv(scene=scene.runtime_scene, config=composition_sim_config()) as env:
        env.reset()
        expert = ClosedLoopDualFrankaExpert(env, handover_strategy="table")
        orientation = expert.orientation_for("left", fixture["object_yaw"] + math.pi)
        with env.supervisor.query_context() as query:
            robot = query.robots["left"]
            robot.reset(np.asarray(fixture["failed_q"]), width_m=0.08)
            coarse = robot.solve_ik(np.asarray(fixture["grasp_position"]), orientation, exhaustive=True)
            assert coarse.valid and coarse.orientation_error_rad > 0.01
            precise = robot.solve_ik(
                np.asarray(fixture["grasp_position"]), orientation, exhaustive=True, precise=True
            )
            assert precise.valid and precise.position_error_m <= 0.0005
            assert precise.orientation_error_rad <= 0.01
            assert precise.joint_margin_rad > 0.0


def test_outer_center_uses_reachable_high_route_without_lowering_height_or_moving_contact_column():
    fixture = json.loads(
        (Path(__file__).parents[1] / "fixtures/recorded_outer_high_route18.json").read_text()
    )
    scene = make_composition_scene(275568970)
    with CausalDualFrankaEnv(scene=scene.runtime_scene, config=composition_sim_config()) as env:
        env.reset()
        before = (env.world.control_step, env.world.physics_step)
        expert = ClosedLoopDualFrankaExpert(env, handover_strategy="table")
        name, yaw, pregrasp, grasp = fixture["values"]
        pregrasp, grasp = np.asarray(pregrasp), np.asarray(grasp)
        high = pregrasp.copy()
        high[2] = 0.28
        with env.supervisor.query_context() as query:
            query.set_state(fixture["state"]["world"])  # Geometry fixture in the isolated query client.
            orientation = expert.orientation_for(name, yaw)
            solution = query.robots[name].solve_ik(grasp, orientation, exhaustive=True, precise=True)
            assert solution.valid
            path = expert._continuous_grasp_ingress(name, orientation, solution, grasp, pregrasp, high)
            assert path is not None
            assert path["high_position"][2] == high[2]
            assert abs(np.linalg.norm(path["high_position"][:2] - high[:2]) - 0.02) < 1e-12
            positions = np.asarray([position for position, _ in path["path"]])
            np.testing.assert_array_equal(positions[:, :2], np.tile(grasp[:2], (len(positions), 1)))
            assert np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1)) <= 0.002 + 1e-12
        assert (env.world.control_step, env.world.physics_step) == before
