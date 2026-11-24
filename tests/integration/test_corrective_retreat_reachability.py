"""A reachable miss cannot certify its subsequent fixed-height withdrawal."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pybullet")

from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv
from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import (
    _contact_miss_retreat_plan,
    composition_sim_config,
)
from alpha_gym.benchmarks.causal_dual_franka_composition.scene import make_composition_scene


def test_original_contact_probe_with_invalid_retreat_is_filtered_without_changing_radius():
    fixture = json.loads((Path(__file__).parents[1] / "fixtures/recorded_contact_retreat17.json").read_text())
    scene = make_composition_scene(fixture["scene_seed"])
    with CausalDualFrankaEnv(scene=scene.runtime_scene, config=composition_sim_config()) as env:
        env.reset()
        initial_steps = (env.world.control_step, env.world.physics_step)
        before = {name: robot.arm_qpos() for name, robot in env.world.robots.items()}
        nominal = np.asarray(fixture["nominal_probe"])
        orientation = np.asarray(fixture["orientation"])
        with env.supervisor.query_context() as query:
            for name, robot in query.robots.items():
                robot.reset(np.asarray(fixture["q"][name]), width_m=0.08)
            start = {name: robot.arm_qpos() for name, robot in query.robots.items()}
            for key, expected in (("failed_probe", False), ("feasible_probe", True)):
                candidate = np.asarray(fixture[key])
                assert (
                    abs(np.linalg.norm(candidate[:2] - nominal[:2]) - fixture["contact_xy_magnitude_m"])
                    < 1e-12
                )
                solution = query.robots["right"].solve_ik(candidate, orientation, exhaustive=True)
                assert solution.valid  # Both would pass the old endpoint-only candidate filter.
                targets = {**start, "right": solution.qpos}
                result = _contact_miss_retreat_plan(env, "right", targets, candidate, orientation)
                if expected:
                    assert result is not None
                    np.testing.assert_array_equal(result[0], candidate + [0.0, 0.0, 0.18])
                    assert np.all(result[1] >= query.robots["right"].lower_limits)
                    assert np.all(result[1] <= query.robots["right"].upper_limits)
                else:
                    assert result is None
        for name, robot in env.world.robots.items():
            np.testing.assert_array_equal(robot.arm_qpos(), before[name])
        assert (env.world.control_step, env.world.physics_step) == initial_steps
