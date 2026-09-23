"""The generic recorder collects both arms without entering a removed backend."""

import pytest

from alpha_gym.baselines.data_gen import collect
from alpha_gym.benchmarks import list_tasks


@pytest.mark.parametrize("task_id", list_tasks())
def test_two_seed_collection_uses_full_dual_arm_state(task_id, tmp_path):
    dataset = collect(
        task_id,
        method="scripted",
        out=tmp_path / "episodes",
        n_episodes=2,
        seeds=[7, 8],
        sim_kwargs_override={"max_episode_steps": 3},
        accept_failed=True,
    )
    episodes = dataset.episodes
    assert len(episodes) == 2
    assert [episode.seed for episode in episodes] == [7, 8]
    assert all(episode.qpos.shape == (3, 14) for episode in episodes)
    expected_action_dim = 14 if "franka" in task_id else 20
    assert all(episode.action.shape == (3, expected_action_dim) for episode in episodes)
    assert all(episode.sim_backend == "pybullet" for episode in episodes)
