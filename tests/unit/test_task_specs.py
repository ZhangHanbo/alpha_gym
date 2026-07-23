"""Smoke tests for the per-direction task suites.

These don't instantiate the SimBackend (that requires sim install in the
maniskill env). They just verify the TaskSpec registry is populated and
each spec has the required fields.
"""

import pytest

from alpha_gym.benchmarks import REGISTRY, get


@pytest.fixture(scope="module")
def task_ids():
    return [
        "dexterous.cabinet_open",
        "object_centric.franka_tabletop",
        "articulated.door_open",
        "mobile.robocasa_pickplace",
    ]


def test_all_directions_registered(task_ids):
    missing = [t for t in task_ids if t not in REGISTRY]
    assert not missing, f"task specs missing from REGISTRY: {missing}"


@pytest.mark.parametrize(
    "task_id",
    [
        "dexterous.cabinet_open",
        "object_centric.franka_tabletop",
        "articulated.door_open",
        "mobile.robocasa_pickplace",
    ],
)
def test_spec_fields(task_id):
    spec = get(task_id)
    assert spec.task_id == task_id
    assert spec.direction in {"dexterous", "object_centric", "articulated", "mobile"}
    assert spec.embodiment_name in {"franka", "leap", "stretch"}
    assert spec.sim_backend in {"maniskill", "isaaclab", "pybullet"}
    assert spec.horizon > 0
    assert spec.success is not None
