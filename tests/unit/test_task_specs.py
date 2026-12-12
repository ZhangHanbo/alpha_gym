"""Registry-wide TaskSpec invariants — EVERY task, not a sample.

These don't instantiate SimBackends; they enforce that the registry can't
drift back into the audited failure modes (unlabeled placeholder tasks,
unknown embodiments, missing success criteria).
"""

import pytest

from alpha_gym.benchmarks import REGISTRY, get, list_tasks
from alpha_gym.benchmarks._spec import DIRECTIONS, IMPLEMENTATION_STATUSES
from alpha_gym.simulations.embodiments import REGISTRY as EMBODIMENTS


def test_registry_populated():
    assert len(REGISTRY) == 2


@pytest.mark.parametrize("task_id", sorted(REGISTRY))
def test_spec_fields(task_id):
    spec = get(task_id)
    assert spec.task_id == task_id
    assert spec.direction in DIRECTIONS
    assert spec.embodiment_name in EMBODIMENTS, (
        f"{task_id} references unknown embodiment {spec.embodiment_name!r}"
    )
    assert spec.sim_backend in {"pybullet"}
    assert spec.horizon > 0
    assert spec.success is not None
    # The honesty flag is mandatory and first-class (register() enforces it;
    # this guards against anyone bypassing register()).
    assert spec.implementation_status in IMPLEMENTATION_STATUSES


def test_implemented_tasks_form_the_working_benchmark():
    implemented = [t for t in list_tasks() if get(t).implementation_status == "implemented"]
    assert set(implemented) == {
        "object_centric.franka_dual_pnp_v1",
        "long_horizon.flexiv_rearrange_v1",
    }


@pytest.mark.parametrize(
    ("recorded_id", "current_id"),
    [
        ("object_centric.causal_dual_franka_v1", "object_centric.franka_dual_pnp_v1"),
        ("long_horizon.causal_dual_flexiv_t08_v1", "long_horizon.flexiv_rearrange_v1"),
    ],
)
def test_old_task_ids_resolve_to_the_canonical_spec(recorded_id, current_id):
    assert get(recorded_id).task_id == current_id
    assert recorded_id not in list_tasks()


def test_placeholders_do_not_claim_smoke_envs_as_results():
    # Every spec_only task must NOT be labeled implemented even though many
    # of them are wired to a runnable PickCube smoke env.
    for t in list_tasks():
        spec = get(t)
        if spec.metadata.get("blocker") or "placeholder" in str(spec.metadata).lower():
            assert spec.implementation_status != "implemented", t


def test_unlabeled_registration_rejected():
    from alpha_gym.benchmarks import register
    from alpha_gym.benchmarks._spec import TaskSpec

    with pytest.raises(ValueError, match="implementation_status"):
        register(TaskSpec(task_id="test.unlabeled", direction="object_centric", embodiment_name="franka"))


def test_public_registry_values_cannot_mutate_registered_specs():
    task_id = "object_centric.franka_dual_pnp_v1"
    exposed = REGISTRY[task_id]
    exposed.horizon = 1
    exposed.sim_kwargs["poison"] = True
    fresh = get(task_id)
    assert fresh.horizon == 1600
    assert "poison" not in fresh.sim_kwargs
