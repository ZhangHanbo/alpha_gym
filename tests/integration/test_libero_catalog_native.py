"""One native saved episode per catalog suite in each isolated interpreter."""

import os

import numpy as np
import pytest

from alpha_gym import make_env, preflight
from alpha_gym.catalog import task_entry

SUITES = {
    "classic": ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"],
    "pro": [
        f"libero_{family}_{variation}"
        for family in ("spatial", "object", "goal", "10")
        for variation in ("swap", "task", "object", "lan")
    ],
}


@pytest.mark.parametrize(
    "edition,suite",
    [
        pytest.param(
            edition,
            suite,
            marks=pytest.mark.skipif(
                os.getenv(f"ALPHA_GYM_TEST_LIBERO_{edition.upper()}") != "1",
                reason=f"Requires the isolated LIBERO {edition} interpreter",
            ),
        )
        for edition, suites in SUITES.items()
        for suite in suites
    ],
)
def test_native_suite_saved_case_matches_offline_instruction(edition, suite):
    env_id = f"libero_{edition}/v1"
    task = f"{suite}/0"
    expected = task_entry(f"libero_{edition}", task)
    checked = preflight(env_id, task=task, instance=49)
    assert checked["checked"] == "native_case" and checked["horizon"] == expected["horizon"]
    with make_env(env_id, task=task, instance=49) as env:
        obs, info = env.reset(seed=0)
        assert info["libero_revision"] == expected["revision"]
        assert info["instance"] == 49 and info["control_step"] == 0
        assert obs["instruction"] == expected["label"]
        rgb = env.render()["rgb"]
        assert rgb.ndim == 3 and rgb.shape[-1] == 3 and rgb.std() > 1
        _, reward, _, _, result = env.step([0, 0, 0, 0, 0, 0, -1])
        assert result["control_step"] == 1 and np.isfinite(reward)
