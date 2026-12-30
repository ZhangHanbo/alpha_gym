"""Split groups include both views. Teacher de-duplication requires identical contents."""

import pytest

from tools.rua.index_pairs import _unique


def test_shared_reset_keeps_all_views_and_distinct_expert_solutions():
    row = dict(
        group="benchmark_rgb/libero", teacher=0, public=2, task="pour", reset="a", steps=8, content="x"
    )
    rows = [
        row,
        dict(row, group="robot_rgbd/libero", teacher=4, public=1),
        dict(row, teacher=1, public=0, content="y"),
        dict(row, teacher=2, public=3, task="fill"),
        dict(row, teacher=3, public=4, reset="b"),
    ]
    index = _unique(rows)
    assert index["pairs"] == 5
    assert index["reset_groups"] == 2
    assert index["unique_teachers"] == 4
    assert index["unique_teacher_steps"] == 32
    assert [x["use_teacher_once"] for x in index["splits"]["a"]] == [True, False, True, True]
    assert [x["public"] for x in index["splits"]["a"]] == [2, 1, 0, 3]
    with pytest.raises(ValueError, match="length"):
        _unique([row, dict(row, steps=9)])
    with pytest.raises(ValueError, match="Empty"):
        _unique([])


def test_assignment_is_stable_when_other_resets_are_added():
    from tools.rua.split_pairs import _assign

    train, held = (f"{n:064x}" for n in (1, 5))
    left, right = "benchmark_rgb/libero", "robot_rgbd/libero"

    def both(i):
        return [dict(group=group, public=i) for group in (left, right)]

    original, _ = _assign(dict(pairs=2, splits={held: both(0)}))
    all_groups, folds = _assign(dict(pairs=4, splits={held: both(0), train: both(1)}))
    for group in left, right:
        assert original[group][0] == all_groups[group][0] == "validation"
        assert all_groups[group][1] == "train"
    assert list(folds["train"]) == [train]
    assert list(folds["validation"]) == [held]


@pytest.mark.parametrize(
    "index",
    [
        dict(pairs=1, splits={"broken": [dict(group="g", public=0)]}),
        dict(pairs=1, splits={"0" * 64: [dict(group="g", public=None)]}),
        dict(pairs=2, splits={"0" * 64: [dict(group="g", public=0)]}),
        dict(pairs=2, splits={f"{n:064x}": [dict(group="g", public=0)] for n in (1, 5)}),
    ],
)
def test_split_fails_closed_on_ambiguous_or_missing_links(index):
    from tools.rua.split_pairs import _assign

    with pytest.raises(ValueError):
        _assign(index)
