"""Count physical effects separately from syntactic ordering and elapsed time."""

import pytest

from alpha_gym.data_engine.rua.horizon import Transitions, structure
from alpha_gym.data_engine.tasks.handoffs import confirmation
from alpha_gym.data_engine.tasks.restock import REFERENCE as KITCHEN
from alpha_gym.data_engine.tasks.service import REFERENCE as TABLE


@pytest.mark.parametrize(
    "task,skills,sites,edges,chain",
    [
        (KITCHEN, {"pick_place": 21, "close_drawer": 1}, 9, 33, 12),
        (TABLE, {"pick_place": 15}, 7, 20, 9),
    ],
)
def test_long_task_has_grounded_preconditions(task, skills, sites, edges, chain):
    measured = structure(task)
    assert measured["effects"] == sum(skills.values())
    assert measured["skill_counts"] == skills
    assert measured["placement_sites"] == sites
    assert measured["movable_objects"] == 3
    assert measured["state_dependencies"] == edges
    assert measured["state_chain_length"] == chain
    assert measured["ordered_dependencies"] == skills["pick_place"] - 1
    for op in measured["stages"]:
        for requirement in op["prerequisites"]:
            parent = measured["stages"][requirement["stage"] - 1]
            assert parent["stage"] < op["stage"]
            fact, *keys = requirement["predicate"]
            if fact == "placed":
                assert keys == [parent["object"], parent["destination"]]
            elif fact == "vacant":
                assert keys == [parent["source"]] == [op["destination"]]
            else:
                assert fact == "completed" and parent["stage"] + 1 == op["stage"]


def _run(task, *, drop=False, evidence=True):
    audit = Transitions(task)
    active = {}
    for stage in audit.stages:
        i = stage["stage"]
        item = stage["object"]
        active.pop(item, None)
        if stage["effect"] != "native":
            active[item] = stage["effect"]
        final = i == len(audit.stages)
        if final and drop:
            active.pop(next(iter(active)))
        audit.update(audit.tick + 1, i, final, list(active.values()) if evidence else None)
        if not final:
            for pause in range(13):
                current = [] if i == 1 and pause in (0, 1, 12) else list(active.values())
                audit.update(audit.tick + 1, i, False, current if evidence else None)
    return audit.finish(audit.tick)


@pytest.mark.parametrize("task", [TABLE, KITCHEN])
def test_measure_support_without_padding_terminal_ticks_or_hiding_losses(task):
    events = _run(task)
    assert events[0]["following_steps"] == 10
    assert events[0]["supported_steps"] == 8
    assert events[1]["supported_steps"] == 10
    assert events[-1]["following_steps"] == (None if task == KITCHEN else 0)
    with pytest.raises(ValueError, match="final placement"):
        _run(task, drop=True)
    assert all(e["supported_steps"] is None for e in _run(task, evidence=False))


@pytest.mark.parametrize(
    "bad", [[], ["native"], ["on(first,blue)"], ["on(first,red)", "on(first,blue)"], ["on(first,red)"] * 2]
)
def test_missing_conflicting_or_wrong_effect_is_rejected(bad):
    with pytest.raises(ValueError):
        Transitions(TABLE).update(1, 1, False, bad)


def test_recount_stale_effect_missing_frame_mixed_evidence_and_wrong_clock():
    effect = ["on(first,red)"]
    for update in [
        (2, 1, False, effect),
        (2, 0, False, None),
        (3, 0, False, effect),
        (2, 2, False, []),
        (2, True, False, []),
    ]:
        audit = Transitions(TABLE)
        audit.update(1, 0, False, effect)
        with pytest.raises(ValueError):
            audit.update(*update)
        with pytest.raises(ValueError, match="Incomplete"):
            audit.finish(1)
    with pytest.raises(ValueError, match="registered"):
        structure("behavior1k/example")


def test_host_confirmation_keeps_positive_contacts_only():
    row = confirmation(
        dict(
            verified_operations=1,
            native_success=False,
            training_task={},
            facts={
                "on(first,yellow)": False,
                "on(first,red)": True,
                "intact(first)": True,
                "safe": True,
            },
        )
    )
    assert row == dict(completed=1, verdict={}, native=False, supported=["on(first,red)"])
