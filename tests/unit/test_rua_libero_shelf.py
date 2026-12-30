"""Book identity, slot relation, motion order and causal training labels."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import libero_landmarks
from alpha_gym.data_engine.harness.adapters import libero_shelf as public
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.symbolic import SearchStats, search
from alpha_gym.data_engine.planning.tamp import refinements
from alpha_gym.data_engine.privileged import libero_shelf as private
from alpha_gym.data_engine.rua.context import annotate, plan
from alpha_gym.data_engine.rua.coverage import bindings
from alpha_gym.data_engine.tasks.catalog import registered

PREFIX = "libero_classic/libero_90/"
CASES = [
    ("86", "shelf_insert", "black book"),
    ("87", "shelf_top", "left yellow book"),
    ("88", "shelf_insert", "right yellow book"),
    ("89", "shelf_slide", "right yellow book"),
]


@pytest.mark.parametrize("number,goal,book", CASES)
def test_book_and_shelf_level_both_bind(number, goal, book):
    ref = PREFIX + number
    text = registered(ref)["instruction"]
    assert public_goal(text, "libero_classic") == goal
    intent = private.binding(ref)
    assert intent == public.Intent(goal, book)
    assert book in " ".join(plan(text))
    family, profiles = bindings(ref)
    assert family == "bookshelf" and len(profiles) == 2
    for profile in profiles:
        (program,) = programs(goal, profile, registry("libero_classic", profile), {})
        assert program.calls == public.PATHS[goal]
    moves = list(private.identities(intent))
    problem = private._problem(intent)
    ((ops, _),) = search(problem, lambda op, _: [op.name], stats=SearchStats())
    assert list(ops) == [move["operator"] for move in moves]

    def accepted(actions):
        return refinements(dict(goal=goal, selected=0, alternatives=[dict(moves=actions)]), text)

    assert accepted(moves)
    assert not accepted(moves[:-1])
    for k in ("operator", "object", "relation", "container"):
        assert not accepted([*moves[:-1], dict(moves[-1], **{k: "other"})])
    if goal == "shelf_slide":
        assert not accepted(moves[::-1]) and not accepted(moves[1:])
        assert not search(
            problem, lambda op, _: [] if op.name == "lay_flat" else [op.name], stats=SearchStats()
        )


def _seen(y, z):
    return dict(position=[-0.2, y, z], direction=[0, 1, 0], frame="world", status="success")


@pytest.mark.parametrize("number,goal,book", CASES)
def test_measured_landmarks_control_the_grasp_and_placement(number, goal, book):
    text = registered(PREFIX + number)["instruction"]
    item, shelf = _seen(-0.13, 0.95), _seen(0.30, 1.09)
    calls = []
    phases = []

    def locate(tool, query):
        calls.append(tool)
        return {book: item, "two level shelf": shelf}[query]

    def stage(name, point, q, grip, ticks, speed):
        phases.append(name)
        calls.append("set_gripper" if point is None else "move_to_pose")
        assert 0 < ticks <= 60
        assert np.isclose(np.linalg.norm(q), 1)
        if point is not None:
            assert np.isfinite(point).all() and 0 < speed <= 0.05
        return dict(status="success", measurements=dict(gripper_width_m=width))

    ctx = SimpleNamespace(obs=dict(instruction=text), call=locate, adapter=SimpleNamespace(stage=stage))
    width = 0.024
    assert public.execute(ctx, goal) == "uncertain"
    assert tuple(calls) == public.PATHS[goal]
    if goal == "shelf_slide":
        assert phases[-6:] == ["release", "withdraw", "retreat", "squeeze", "ready", "push"]
    width = 0.0
    phases.clear()
    assert public.execute(ctx, goal) == "uncertain"
    assert phases[-1] == "pinch"
    phases.clear()
    for direction in (None, [0, np.nan, 0], [1, 0, 0]):
        shelf["direction"] = direction
        assert public.execute(ctx, goal) == "uncertain" and not phases


def test_disambiguation_uses_the_middle_book(monkeypatch):
    def matches(_, query):
        if query == "black book":
            yield 8, np.array([-0.2, -0.14, 0.95]), {}
            return
        yield 2, np.array([-0.25, -0.25, 0.95]), {}
        yield 40, np.array([-0.2, 0.0, 0.95]), {}

    monkeypatch.setattr(libero_landmarks, "_matches", matches)
    assert libero_landmarks.locate({}, "right yellow book")["position"][1] == 0
    assert np.isclose(libero_landmarks.locate({}, "left yellow book")["position"][1], -0.25)
    monkeypatch.setattr(
        libero_landmarks, "_matches", lambda _, query: [] if query == "black book" else matches(_, query)
    )
    assert libero_landmarks.locate({}, "right yellow book")["status"] == "uncertain"


def test_slide_label_explains_a_push_without_claiming_success():
    def at(y):
        return dict(tool="move_to_pose", arguments=dict(grip="closed", position=[-0.28, y, 0.9]))

    previous = dict(action=at(-0.07), receipt=dict(status="success", measurements={"gripper_width_m": 0.002}))
    label = annotate(registered(PREFIX + "89")["instruction"], [at(0.12)], previous)
    assert "Push the exposed edge" in label["rationale"]
    assert label["evidence"]["measurements"] == previous["receipt"]["measurements"]
    assert not public.requested("pick up the book on the left and place it under the cabinet shelf")
