"""The two curricula require real transfers, continuous evidence and a native terminal relation."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import restock_order, service_order
from alpha_gym.data_engine.planning.handoffs import program
from alpha_gym.data_engine.planning.symbolic import SearchStats, search
from alpha_gym.data_engine.rua.context import ANNOTATION, V1, annotate
from alpha_gym.data_engine.rua.qualification import restock_examples, service_examples
from alpha_gym.data_engine.rua.scaling import _motion, _seconds, interval
from alpha_gym.data_engine.tasks import registered
from alpha_gym.data_engine.tasks.handoffs import Handoffs
from alpha_gym.data_engine.tasks.restock import REFERENCE as KITCHEN
from alpha_gym.data_engine.tasks.service import REFERENCE as TABLE
from alpha_gym.data_engine.verification import Verifier, check_examples


@pytest.mark.parametrize(
    ("ref", "count", "examples"), [(TABLE, 15, service_examples), (KITCHEN, 22, restock_examples)]
)
def test_curriculum_goals_and_negative_traces(ref, count, examples):
    task = registered(ref)
    assert task["origin"] == "generated"
    assert len(set(task["process"])) == len(task["process"]) == count
    assert registered(ref.partition("@")[0])["origin"] == "native"
    suite = examples()
    assert all(check_examples(task, suite).values())
    # A native goal alone, or two physical effects at one tick, cannot fill a missing stage.
    verifier = Verifier(task)
    first, *remaining = suite["reference"]
    assert not verifier.check(first).success
    for _ in range(count + 3):
        assert not verifier.check(remaining[-1]).success
    assert verifier.index == 0
    for skip in range(count):
        verifier = Verifier(task)
        for i, frame in enumerate(suite["reference"]):
            if i != skip + 1:
                assert not verifier.check(frame).success
    with pytest.raises(ValueError, match="Missing"):
        Verifier(task).check({"native": False})


@pytest.mark.parametrize("kitchen", [False, True])
def test_geometric_failure_at_a_single_handoff_invalidates_the_plan(kitchen):
    order = restock_order if kitchen else service_order
    task = program(
        order.ITEMS if kitchen else order.BOWLS,
        order.STATIONS if kitchen else order.CHECKPOINTS,
        order.BINS if kitchen else order.FINISH,
        order.route(),
        close=kitchen,
    )
    stats = SearchStats()
    expected = [f"serve_{item}_{station}" for item, _, station in order.route()]
    if kitchen:
        expected.append("close_drawer")
    [(operators, witnesses)] = search(task, lambda op, prefix: [op.name], stats=stats, limit=1)
    assert tuple(expected) == operators == witnesses
    stats = SearchStats()
    assert not search(
        task, lambda op, prefix: [] if op.name == expected[8] else [op.name], stats=stats, limit=1
    )
    assert stats.infeasible[0]["operator"] == expected[8]


def _synthetic_board():
    board = Handoffs(SimpleNamespace(), registered(KITCHEN))
    board._begin()
    board.bodies = {"first": 1, "second": 2, "third": 3}
    board.model = SimpleNamespace(geom_bodyid=np.arange(6))
    board.table, board.fingers = 4, {5}
    board.floor = dict.fromkeys(board.bodies, 1.0)
    board.centres = {
        name: np.array([i * 0.12, 0.0, 1.0])
        for i, name in enumerate((*restock_order.STATIONS, *restock_order.BINS))
    }
    board.data = SimpleNamespace(xpos=np.ones((6, 3)), xmat=np.tile(np.eye(3).reshape(-1), (6, 1)))
    return board


def test_physical_counter_requires_lift_support_release_and_upright():
    board = _synthetic_board()

    def tick(step, touching=(), raised=False, upright=True):
        board.data.xpos[1] = [0.0, 0.0, 1.1 if raised else 1.0]
        board.data.xmat[1, 8] = float(upright)
        board.data.contact = [SimpleNamespace(geom1=1, geom2=v, dist=0.0) for v in touching]
        board.data.ncon = len(touching)
        record = board._check(dict(success=False, control_step=step))
        assert not record["success"]
        return record["native_metrics"]["transition_steps"]

    assert tick(0, (4,)) == []
    assert tick(1, (4,)) == []  # just slid there
    assert tick(2, (5,), True) == []
    assert tick(3, (4, 5)) == []  # still held
    assert tick(4) == []  # airborne
    assert tick(5, (4,), upright=False) == []
    assert tick(6, (4,)) == [6]
    assert tick(7, (4,)) == [6]


@pytest.mark.parametrize("ref", [TABLE, KITCHEN])
def test_labels_are_recomputable_from_public_history_and_version(ref):
    instruction = registered(ref)["instruction"]
    first = dict(tool="locate", arguments={})
    carry = dict(tool="carry", arguments={"object": "first item from red", "target": "green"})
    prior = dict(action=first, receipt=dict(status="success", station="red", offset_m=[0.001, 0.002]))
    legacy = annotate(instruction, [carry], prior, version=V1)
    label = annotate(instruction, [carry], prior)
    assert legacy["source"] == V1 and label["source"] == ANNOTATION
    assert "red" in str(label["plan"]) and "green" in label["rationale"]
    assert "station" not in legacy["evidence"]
    assert label["evidence"]["station"] == "red"
    assert "evidence" not in label["calls"][0]
    with pytest.raises(ValueError, match="version"):
        annotate(instruction, [first], None, version="future")


def test_active_seconds_exclude_retries_idle_and_double_cover_quaternions():
    def pose(x, sign):
        return dict(
            end_effector_position_relative=[x, 0, 0],
            end_effector_rotation_relative=[0, 0, 0, sign],
            gripper_qpos=[0, 0],
        )

    def frames(values):
        return (dict(step=i, proprioception=pose(x, (-1) ** i)) for i, x in enumerate(values))

    assert not _motion(pose(0.0, 1), pose(1.0e-6, -1))
    out = _seconds(frames([0.0, 0.02, 0.02, 0.05, 0.07]), 0.05, 4, {2})
    assert out == dict(steps=4, seconds=0.2, active_s=0.1, excluded_steps=1)
    with pytest.raises(ValueError, match="idle"):
        _seconds(frames([1.0, 1.0]), 0.05, 1, set())
    with pytest.raises(ValueError, match="Missing reset"):
        _seconds(iter(()), 0.05, 1, set())
    assert interval(1, 1) == [0.20655, 1.0]
    with pytest.raises(ValueError, match="cohort"):
        interval(1, 0)
