"""Split machinery: seed partitions + honest refusal of unimplemented axes."""

import pytest

from alpha_gym.benchmarks.evaluation.splits import (
    _PER_TASK_EXTRA,
    TEST,
    TRAIN,
    Split,
    UnsupportedSplitError,
    available_splits,
    get_split,
    register_split,
)


def test_train_test_ranges_disjoint():
    assert TRAIN.seed_hi <= TEST.seed_lo
    assert TRAIN.seed_lo < TRAIN.seed_hi
    assert TEST.seed_lo < TEST.seed_hi


def test_every_registered_task_has_train_and_test():
    from alpha_gym.benchmarks import list_tasks

    for tid in list_tasks():
        names = available_splits(tid)
        assert "train" in names and "test" in names


def test_unimplemented_novel_split_errors():
    with pytest.raises(UnsupportedSplitError, match="does not implement"):
        get_split("object_centric.causal_dual_franka_v1", "novel_object")


def test_unknown_split_name_errors():
    with pytest.raises(UnsupportedSplitError, match="unknown split"):
        get_split("object_centric.causal_dual_franka_v1", "wednesday")


def test_register_split_roundtrip():
    tid = "test.fake_task"
    try:
        register_split(tid, Split("novel_object", 2000, 3000,
                                  reset_options={"object_set": "test"}))
        s = get_split(tid, "novel_object")
        assert s.seed_lo == 2000
        assert s.reset_options["object_set"] == "test"
        assert "novel_object" in available_splits(tid)
    finally:
        _PER_TASK_EXTRA.pop(tid, None)


def test_train_test_not_registrable():
    with pytest.raises(ValueError, match="universal"):
        register_split("t", Split("train", 0, 10))
