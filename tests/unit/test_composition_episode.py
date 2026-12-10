import numpy as np
import pytest

from alpha_gym.benchmarks.causal_dual_franka_composition import make_composition_episode


def test_live_composition_accepts_a_legal_non_teacher_choice_and_checks_collateral():
    pytest.importorskip("pybullet")
    episode = make_composition_episode("train_any_00")
    world = episode.env.world
    try:
        assert not episode.score().success
        teacher = episode.targets[0]
        (alternate,) = next(
            tasks for tasks in episode.alternatives if tasks[0].object_name != teacher.object_name
        )
        for name, position in (
            (alternate.object_name, alternate.target_position + np.array([0.0, 0.0, 0.01])),
            (teacher.object_name, episode.initial_positions[teacher.object_name]),
        ):
            body = world.object_body_id(name)
            _, orientation = world.p.getBasePositionAndOrientation(body, physicsClientId=world.client)
            world.p.resetBasePositionAndOrientation(body, position, orientation, physicsClientId=world.client)
            world.p.resetBaseVelocity(body, (0, 0, 0), (0, 0, 0), physicsClientId=world.client)
        assert not episode.score().success
        world.step_physics(30)
        physics_step = world.physics_step
        assert episode.score().success
        assert world.physics_step == physics_step
        assert episode.env.task is teacher
        assert episode.env.placement.stable_count == 0
        teacher_body = world.object_body_id(teacher.object_name)
        shifted = episode.initial_positions[teacher.object_name] + np.array([0.03, 0, 0])
        world.p.resetBasePositionAndOrientation(
            teacher_body, shifted, orientation, physicsClientId=world.client
        )
        score = episode.score()
        assert not score.success
        assert score.target_results[alternate.object_name]
        assert np.isclose(score.max_unrequested_displacement_m, 0.03)
    finally:
        episode.env.close()
