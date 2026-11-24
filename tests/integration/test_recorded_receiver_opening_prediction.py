import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pybullet")

from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv
from alpha_gym.benchmarks.causal_dual_franka.programs import MoveBlockTask
from alpha_gym.benchmarks.causal_dual_franka.scene import CausalSceneSpec
from alpha_gym.simulations.pybullet.config import DualFrankaConfig, PhysicsConfig
from alpha_gym.simulations.runtime_v2 import ActionCommand


def test_recorded_receiver_descent_forecasts_the_commanded_opening():
    fixture = json.loads(
        (Path(__file__).parents[1] / "fixtures/recorded_air_receiver_opening.json").read_text()
    )
    configuration = fixture["config"]
    configuration["physics"] = PhysicsConfig(**configuration["physics"])
    task = fixture["task"]
    task["target_position"] = np.asarray(task["target_position"])
    with CausalDualFrankaEnv(
        scene=CausalSceneSpec(**fixture["scene"]), config=DualFrankaConfig(**configuration)
    ) as env:
        env.reset()
        env.set_task(MoveBlockTask(**task))
        env.set_state(fixture["state"])
        before = env.robot_state("left").gripper_width_m
        result = env.step(
            ActionCommand(np.asarray(fixture["requested_action"]), fixture["action_contract"], "joint")
        )
        assert result.info["supervisor"]["accepted"]
        assert result.info["supervisor"]["motor_command"][7] > before
        assert not result.info["safety_violation"]
        assert env.config.allowed_finger_penetration_m == 0.002
        assert env.config.preventive_finger_penetration_fraction == 0.5
