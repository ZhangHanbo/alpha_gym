"""A detached fall forecast cannot replace recorded pre-grasp stability."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import groceries
from alpha_gym.data_engine.harness.adapters.libero_operations import PATHS
from alpha_gym.data_engine.privileged import passive
from alpha_gym.data_engine.rua.context import annotate


def test_drops_require_short_vertical_downward_motion():
    delta = np.array([[0.0, 0.0, 0.12], [0.001, 0.0, 0.01]])
    v = np.array([[0.0, 0.0, -0.75, 0.0, 0.0, 0.0], [0.0] * 6])
    assert passive._vertical(delta, v)
    for index, value in enumerate([0.04, 0.04, 0.75, 0.3, 0.3, 0.3]):
        changed = v.copy()
        changed[0, index] = value
        assert not passive._vertical(delta, changed)
    for speed in (-1.1, -8.5, float("nan")):
        changed = v.copy()
        changed[0, 2] = speed
        assert not passive._vertical(delta, changed)
    for idx in range(3):
        changed = delta.copy()
        changed[1, idx] = 0.22
        assert not passive._vertical(changed, v)


def test_drop_restriction_does_not_apply_to_book_or_classic():
    for environment, task in [("libero_pro", "libero_10_task/4"), ("libero_classic", "libero_10/0")]:
        case = SimpleNamespace(env_id=environment, task_id=task)
        assert passive.probe(None, None, case, dict(max_speed_m_s=0.71)) is None


def test_recorded_world_must_confirm_final_settling_of_every_body():
    proof = dict(
        schema=passive.SCHEMA,
        hold_steps=groceries.HOLD_STEPS,
        initial_xyz=[[0.1, 0.2, 0.63], [0.3, 0.4, 0.58]],
        position_offsets=[1, 8],
        velocity_offsets=[1, 7],
    )
    world = dict(
        qpos=[0.0, 0.1, 0.2, 0.51, 1.0, 0.0, 0.0, 0.0, 0.3, 0.4, 0.51, 1.0, 0.0, 0.0, 0.0], qvel=[0.0] * 13
    )
    assert passive.confirmed(proof, world)
    assert not passive.confirmed(dict(proof, position_offsets=[1, 1]), world)
    assert not passive.confirmed(dict(proof, velocity_offsets=[1, 11]), world)
    assert not passive.confirmed(dict(proof, velocity_offsets=[-1, 7]), world)
    assert not passive.confirmed(dict(proof, hold_steps=1), world)
    for field, i, value in [
        ("qpos", 1, 0.105),
        ("qpos", 10, 0.4),
        ("qvel", 3, 0.2),
        ("qvel", 12, 4.0),
        ("qpos", 8, float("nan")),
    ]:
        changed = {k: list(v) for k, v in world.items()}
        changed[field][i] = value
        assert not passive.confirmed(proof, changed)


def test_protruding_item_does_not_change_the_measured_empty_rim():
    before = dict(position=[0.0, 0.265, 0.426], height_m=0.154)
    after = dict(position=[0.0, 0.25, 0.426], height_m=0.177)
    result = groceries._rim(before, after)
    assert result["position"] == after["position"]
    assert result["height_m"] == 0.154 and after["height_m"] == 0.177
    with pytest.raises(ValueError, match="basket_moved"):
        groceries._rim(before, dict(after, position=[0.25, 0.25, 0.426]))


def test_settle_decision_is_made_from_language_before_any_detection():
    text = "place alphabet soup and tomato sauce into basket"
    requests = []

    def call(name, **kwargs):
        requests.append(dict(tool=name, arguments=kwargs))
        return dict(status="failed")

    ctx = SimpleNamespace(obs=dict(instruction=text), call=call)
    assert groceries.pack(ctx) == "failed"
    assert requests == [dict(tool="set_gripper", arguments=dict(grip="open", max_steps=groceries.HOLD_STEPS))]
    assert PATHS["double_basket"][0] == "set_gripper"
    label = annotate(text, requests, None)
    assert "still" in label["rationale"] and "settle" in label["plan"][0]
    assert label["evidence"] == {"source": "observation"}
