"""Both retained factories must honor the public horizon and action contracts."""

import numpy as np
import pytest

from alpha_gym.benchmarks import get, list_tasks, make
from alpha_gym.benchmarks._spec import TaskSpec, make_backend


@pytest.mark.parametrize("task_id", list_tasks())
def test_explicit_horizon_and_both_arms(task_id):
    spec, backend = make(task_id, sim_kwargs_override={"seed": 3, "max_episode_steps": 2})
    try:
        backend.reset(seed=3)
        assert len(backend.runtime.robot_names) == 2
        initial = backend.get_state()
        action = np.zeros(backend.embodiment.controller_layout.action_dim)
        assert backend.step(action)[3] is False
        assert backend.step(action)[3] is True
        backend.set_state(initial)
        assert backend.step(action)[3] is False
        assert backend.step(action)[3] is True
        backend.reset(seed=3)
        assert backend.step(action)[3] is False
    finally:
        backend.close()


def test_missing_runtime_has_no_legacy_fallback():
    spec = TaskSpec(task_id="test.unwired", direction="object_centric", embodiment_name="dual_franka")
    with pytest.raises(ValueError, match="explicit RuntimeV2"):
        make_backend(spec)


def test_removed_backend_is_not_silently_ignored():
    from alpha_gym.simulations.runtime_registry import UnsupportedRuntimeBackendError

    with pytest.raises(UnsupportedRuntimeBackendError):
        make_backend(get("object_centric.causal_dual_franka_v1"), backend="maniskill")
