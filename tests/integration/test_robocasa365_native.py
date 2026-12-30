"""Opt-in checks for registered kitchens outside the 317-task dataset registry."""

import gc
import os
import weakref

import numpy as np
import pytest

from alpha_gym import list_tasks, make_env
from alpha_gym.benchmarks.robocasa365 import dataset_horizon, kitchen_pairs, scenario_seed

pytestmark = pytest.mark.skipif(
    os.getenv("ALPHA_GYM_TEST_ROBOCASA365") != "1",
    reason="Requires the isolated RoboCasa365 runtime and kitchen assets",
)
EXPLORATION_TASKS = [task for task in list_tasks("robocasa365") if dataset_horizon(task) is None]


def test_native_dataset_sets_and_order_match_snapshot():
    from alpha_gym.benchmarks.robocasa365.adapter import _registry

    for group, tasks in _registry().TASK_SET_REGISTRY.items():
        assert list_tasks("robocasa365/v1", task_set=group) == list(tasks)


def _check_frame_and_tick(env):
    rgb = env.render()["rgb"]
    assert rgb.ndim == 3 and rgb.shape[-1] == 3 and rgb.std() > 1
    _, reward, _, _, result = env.step([0] * 12)
    assert result["control_step"] == 1 and np.isfinite(reward)
    assert env.render()["rgb"].std() > 1


@pytest.mark.parametrize("depth", [False, True])
def test_delayed_renderer_cleanup_preserves_new_kitchen_pixels(depth):
    with make_env(
        "robocasa365", task="CloseOven", split="pretrain", camera_depths=depth, seed=11
    ) as env:
        # Keep the old renderer alive across the hard reset, then force its
        # destruction while the replacement context is current.
        backend = env._backend
        old = backend._renderer
        previous = weakref.ref(old)
        env.reset()
        assert backend._renderer is not old

        def pixels():
            image = backend._sim.render(width=256, height=256, camera_name=env.default_camera, depth=depth)
            return image if depth else (image,)

        before = pixels()
        assert before[0].std() > 1
        del old
        gc.collect()
        assert previous() is None
        after = pixels()
        for left, right in zip(before, after, strict=True):
            np.testing.assert_array_equal(left, right)
        _check_frame_and_tick(env)


@pytest.mark.parametrize("task", EXPLORATION_TASKS)
def test_exploration_native_reset_camera_and_step(task):
    with make_env("robocasa365", task=task, split="pretrain", seed=0) as env:
        observation, info = env.reset()
        assert observation["instruction"] and info["exploration_only"] and info["horizon"] == 1000
        assert (info["layout_id"], info["style_id"]) in kitchen_pairs(task, "pretrain")
        _check_frame_and_tick(env)


@pytest.mark.parametrize(
    "name, split, options, expected_seed",
    [
        ("robocasa365/v1", "pretrain", {"instance": 0}, scenario_seed("OpenDrawer", "pretrain", 0)),
        ("robocasa365", "target", {"layout_id": 1, "style_id": 1, "seed": 0}, 0),
    ],
)
def test_native_drawer_case_preserves_initial_state(name, split, options, expected_seed):
    with make_env(name, task="OpenDrawer", split=split, **options) as env:
        _, info = env.reset()
        assert not info["exploration_only"] and info["horizon"] == 750
        assert info["seed"] == expected_seed
        pair = info["layout_id"], info["style_id"]
        assert pair in kitchen_pairs("OpenDrawer", split)
        if "layout_id" in options:
            assert pair == (options["layout_id"], options["style_id"])
        _check_frame_and_tick(env)
        _, repeated = env.reset()
        assert info["reset_sha256"] == repeated["reset_sha256"]
