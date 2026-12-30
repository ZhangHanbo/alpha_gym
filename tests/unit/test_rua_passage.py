"""The public controller and private planner clear the same passage independently."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import libero_passage as policy
from alpha_gym.data_engine.planning.symbolic import SearchStats, search
from alpha_gym.data_engine.privileged import passage
from alpha_gym.data_engine.rua.context import plan


@pytest.mark.parametrize("count", [0, 1, 2])
def test_every_obstruction_is_a_real_precondition(count):
    problem = passage._problem(count)

    def witness(op, prefix):
        yield op.name

    sequence, choices = next(iter(search(problem, witness, stats=SearchStats())))
    assert tuple(sequence) == tuple(choices) == (*(f"clear_{n}" for n in range(count)), "open")
    if count:

        def missing(op, prefix):
            if op.name != f"clear_{count - 1}":
                yield op.name

        assert not list(search(problem, missing, stats=SearchStats()))


def _camera(*, plate_y=-0.018, bowl_x=-0.093, direction=-1, missing=None):
    def call(tool, *, query):
        assert tool == "locate"
        if query == missing:
            return dict(status="uncertain", reason="occluded")
        return dict(
            status="success",
            direction=[0.0, direction, 0.0],
            position={
                "flush top drawer": [0.02, -0.145, 1.089],
                "counter plate": [0.043, plate_y, 0.902],
                "drawer bowl": [bowl_x, 0.012, 0.898],
            }[query],
        )

    return SimpleNamespace(call=call)


@pytest.mark.parametrize(("y", "expected"), [(-0.018, 2), (0.26, 1)])
def test_geometry_not_task_selects_clearing_moves(y, expected):
    stages = []

    def stage(name, point, q, grip, n, speed):
        stages.append(name)
        assert n <= 60 and np.isclose(np.linalg.norm(q), 1)
        return dict(status="success")

    def run(q, moves):
        assert np.isclose(np.linalg.norm(q), 1)
        assert [m[0] for m in moves][-2:] == ["grasp", "pull"]
        np.testing.assert_allclose(moves[-1][1] - moves[2][1], [0, 0.16, 0])
        return dict(status="uncertain", reason="effect_not_confirmed")

    adapter = SimpleNamespace(ctx=_camera(plate_y=y), stage=stage, _run=run)
    assert policy.bottom(adapter)["status"] == "uncertain"
    assert stages.count("release") == expected
    assert "dishes" in plan("Open the bottom drawer of the cabinet")[0]


@pytest.mark.parametrize(
    "changes",
    [
        dict(missing="drawer bowl"),
        dict(missing="counter plate"),
        dict(missing="flush top drawer"),
        dict(direction=1),
        dict(bowl_x=0.046),
    ],
)
def test_no_motion_without_clear_geometry(changes):
    adapter = SimpleNamespace(ctx=_camera(**changes))
    assert policy.bottom(adapter)["status"] == "uncertain"


def test_failure_to_clear_cannot_advance_to_pull():
    adapter = SimpleNamespace(ctx=_camera(), stage=lambda *a: dict(status="failed", reason="tracking_error"))
    assert policy.bottom(adapter) == dict(status="failed", reason="tracking_error", stage="approach")
