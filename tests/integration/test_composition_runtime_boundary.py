import numpy as np
import pytest

pytest.importorskip("pybullet")

from alpha_gym.benchmarks.causal_dual_franka.env import EpisodeBoundaryError
from alpha_gym.benchmarks.causal_dual_franka_composition.legacy_schema import atomic_programs
from alpha_gym.benchmarks.causal_dual_franka_composition.runtime import CompositionProgramEnv
from alpha_gym.benchmarks.causal_dual_franka_composition.scene import make_composition_scene
from alpha_gym.simulations.controllers import JOINT_POSITION
from alpha_gym.simulations.pybullet.config import DualFrankaConfig
from alpha_gym.simulations.runtime_v2 import ActionCommand


def test_policy_boundary_hides_privileged_cursor_and_enforces_budget():
    config = DualFrankaConfig(max_control_steps=2)
    with CompositionProgramEnv(
        scene=make_composition_scene(5),
        program=atomic_programs()[0],
        config=config,
        sampled_initial_configuration=False,
    ) as env:
        env.reset()
        observation = env.policy_observation(render=False)
        assert set(observation) == {"language", "proprio"}
        assert observation["proprio"].shape == (16,)
        assert observation["language"] == atomic_programs()[0].text_en
        assert env.supervisor.collisions.handover_contact_object is None
        with pytest.raises(RuntimeError, match="segment/task"):
            env.set_task(None)
        with pytest.raises(ValueError, match="native 18D"):
            env.step(np.zeros(14))
        values = np.concatenate([np.r_[env.robot_state(name).qpos, 0.08, 20.0] for name in env.robot_names])
        command = ActionCommand(values, JOINT_POSITION, "joint")
        assert not env.step(command).truncated
        assert env.step(command).truncated
        with pytest.raises(EpisodeBoundaryError, match="TIME_LIMIT"):
            env.step(command)
