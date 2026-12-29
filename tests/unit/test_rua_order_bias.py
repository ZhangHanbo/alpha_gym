"""Test that the order diagnostic cannot use the held-out request or feedback to vote."""

from collections import Counter
from types import SimpleNamespace

import pytest

from tools.rua import check_order_bias as order


@pytest.mark.parametrize("held", ["target", "other", "new"])
def test_held_out_request_has_no_vote(held):
    votes = Counter(["target", "target", "other", held])
    before = votes.copy()
    assert order._unique_mode(votes, held) == "target"
    assert votes == before
    assert order._unique_mode(Counter(["target", "other", held]), held) is None
    assert order._unique_mode(Counter(["target", held]), held) is None


def test_unseen_tail_is_scored_as_a_miss_and_failures_are_only_used_for_slicing():
    observe = order.Request("locate", "layout", False)
    act = order.Request("carry", "red", False)
    shifted = order.Request("carry", "green", True)
    follow = order.Request("locate", "path", True)
    episodes = [(observe, act), (observe, act), (observe, act), (observe, shifted, follow)]
    counts = order._score(episodes)
    assert counts["all_turns"] == dict(
        turns=9, tool_matches=8, tool_abstentions=1, exact_matches=7, exact_abstentions=1
    )
    assert counts["after_non_success"] == dict(
        turns=2, tool_matches=1, tool_abstentions=1, exact_matches=0, exact_abstentions=1
    )
    episodes[-1] = (observe, act, follow)
    assert order._score(episodes)["all_turns"]["exact_matches"] == 8


def test_root_labels_only_and_previous_status():
    calls = [
        dict(
            decision_id=0,
            parent_call_id=None,
            caller="agent",
            tool="locate",
            arguments={"query": "layout"},
            outcome={"result": {"status": "uncertain"}},
        ),
        dict(parent_call_id="a", caller="skill", tool="locate", outcome={"result": {"status": "success"}}),
        dict(
            decision_id=1,
            parent_call_id=None,
            caller="agent",
            tool="move_to_pose",
            arguments={},
            outcome={"result": {"status": "success"}},
        ),
    ]
    ep = SimpleNamespace(tool_calls=lambda **kw: iter(calls), decision_count=2)
    choice, retry = order._requests(ep)
    assert choice.tool == "locate" and not choice.after_non_success
    assert retry.tool == "move_to_pose" and retry.after_non_success
    calls[-1]["decision_id"] = 0
    with pytest.raises(ValueError, match="one issued"):
        order._requests(ep)


def test_profile_and_task_are_scored_separately_and_duplicate_resets_rejected(monkeypatch):
    task, other = tuple(order.EXTENSIONS)[:2]
    items = [dict(public_episode=i, task=t, reset=str(i)) for i, t in enumerate([task, other, task, other])]
    private = dict(episodes=items, public="dataset")
    meta = dict(teachers={"sha256": "archive"}, public={"sha256": "dataset", "decisions": 4}, paired=4)
    monkeypatch.setattr(order, "_manifest", lambda *_: (private, "archive"))

    class Dataset:
        profile = "benchmark_rgb"
        digest = "dataset"

        def __init__(self, root):
            pass

        def __len__(self):
            return 4

        def open(self, index):
            from contextlib import nullcontext

            return nullcontext(index)

    monkeypatch.setattr(order, "Dataset", Dataset)
    monkeypatch.setattr(order, "_requests", lambda _: (order.Request("carry", "red", False),))
    result = order._strata(order.Path("unused"), "benchmark_rgb/libero", meta)
    assert len(result) == 2
    assert all(r["all_turns"]["tool_abstentions"] == 2 for r in result.values())
    items[2]["reset"] = items[0]["reset"]
    with pytest.raises(ValueError, match="distinct resets"):
        order._strata(order.Path("unused"), "benchmark_rgb/libero", meta)
    items[2]["public_episode"] = 1
    with pytest.raises(ValueError, match="Mismatched"):
        order._strata(order.Path("unused"), "benchmark_rgb/libero", meta)
