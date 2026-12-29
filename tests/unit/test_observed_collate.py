import numpy as np
import pytest

from alpha_gym.data_engine.observed.collate import pack


def make_row(n=2, a=0, input_varlen=None, target_varlen=None, actions=None):
    return {
        "input": {"varlen": [11, 12]} if input_varlen is None else input_varlen,
        "target": {"varlen": [21, 22]} if target_varlen is None else target_varlen,
        "span": (a, a + n),
        "actions": (np.arange(n * 7, dtype=np.float64).reshape(n, 7) if actions is None else actions),
    }


def test_pack_normal_padding_and_identity():
    r0 = make_row(0, 3)
    r1 = make_row(2, 50, {"varlen": [1, 2, 3]}, {"varlen": [9]})
    r2 = make_row(1, 10)
    rows = [r0, r1, r2]
    before = r1["actions"].copy()
    out = pack(rows)
    assert set(out) == {"input", "target", "lengths", "actions", "mask"}
    assert isinstance(out["input"], list) and isinstance(out["target"], list)
    assert out["input"] == [r["input"] for r in rows]
    assert out["target"] == [r["target"] for r in rows]
    assert all(x is r["input"] for x, r in zip(out["input"], rows))
    assert all(x is r["target"] for x, r in zip(out["target"], rows))
    assert out["input"][1] is not out["target"][1]
    assert out["input"][1] == {"varlen": [1, 2, 3]}
    assert out["target"][1] == {"varlen": [9]}
    assert out["lengths"].dtype == np.int64 and out["lengths"].shape == (3,)
    assert np.array_equal(out["lengths"], np.array([0, 2, 1]))
    assert out["actions"].dtype == np.float64 and out["actions"].shape == (3, 2, 7)
    assert out["mask"].dtype == np.bool_ and out["mask"].shape == (3, 2)
    assert np.array_equal(out["mask"], np.array([[False, False], [True, True], [True, False]]))
    assert np.array_equal(out["actions"][0], np.zeros((2, 7)))
    assert np.array_equal(out["actions"][1], r1["actions"])
    assert np.array_equal(out["actions"][2, 0], r2["actions"][0])
    assert np.array_equal(out["actions"][2, 1], np.zeros(7))
    assert out["actions"].flags.c_contiguous and out["mask"].flags.c_contiguous
    assert out["lengths"].flags.c_contiguous
    assert not np.shares_memory(out["actions"], r1["actions"])
    assert np.array_equal(r1["actions"], before)


def test_all_zero_batch_and_row_count_boundaries():
    out = pack([make_row(0, i) for i in range(64)])
    assert out["lengths"].shape == (64,) and not out["lengths"].any()
    assert out["actions"].shape == (64, 0, 7) and out["mask"].shape == (64, 0)
    assert out["actions"].dtype == np.float64 and out["actions"].flags.c_contiguous
    assert all(len(x["varlen"]) == 2 for x in out["input"])
    with pytest.raises(ValueError):
        pack([])
    with pytest.raises(ValueError):
        pack([make_row(0)] * 65)
    with pytest.raises(ValueError):
        pack((make_row(0),))


def test_max_steps_boundary_and_validation():
    assert pack([make_row(1)], max_steps=1)["actions"].shape == (1, 1, 7)
    assert pack([make_row(0)], max_steps=4096)["actions"].shape == (1, 0, 7)
    out = pack([make_row(4, 9)], max_steps=4)
    assert out["actions"].shape == (1, 4, 7) and out["mask"].all()
    with pytest.raises(ValueError):
        pack([make_row(3)], max_steps=2)
    for bad in (0, 4097, True, False, 4.0, np.int64(4)):
        with pytest.raises(ValueError):
            pack([make_row(0)], max_steps=bad)


def test_missing_extra_and_non_dict_rows():
    row = make_row(0)
    missing = {k: v for k, v in row.items() if k != "actions"}
    for bad in (missing, {**row, "extra": 1}, None, [], "row"):
        with pytest.raises(ValueError):
            pack([bad])


@pytest.mark.parametrize(
    "span",
    [
        (2, 1),
        (-1, 2),
        [0, 2],
        (0.0, 2),
        (False, 2),
        (0, True),
        (0, np.int64(2)),
        (0, 2, 2),
    ],
)
def test_invalid_spans(span):
    row = make_row(2)
    row["span"] = span
    with pytest.raises(ValueError):
        pack([row])


@pytest.mark.parametrize(
    "actions",
    [
        np.zeros((1, 7)),
        np.zeros((2, 6)),
        np.zeros((2, 7), dtype=np.int64),
        np.zeros((2, 7), dtype=np.float32),
        [[0.0] * 7, [0.0] * 7],
    ],
)
def test_invalid_action_arrays(actions):
    row = make_row(2)
    row["actions"] = actions
    with pytest.raises(ValueError):
        pack([row])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_actions(value):
    row = make_row(2)
    row["actions"][0, 0] = value
    with pytest.raises(ValueError):
        pack([row])
