import pytest

from alpha_gym.data_engine.observed.buckets import batches


def test_greedy_packing_preserves_identity_and_order():
    rows = [
        {"id": 0, "span": (0, 0)},
        {"id": 1, "span": (0, 2)},
        {"id": 2, "span": (0, 3)},
        {"id": 3, "span": (1, 4)},
    ]
    out = list(batches(rows, batch_size=3, max_cells=6))
    assert len(out) == 2
    assert out[0] == rows[:2] and out[1] == rows[2:]
    assert all(type(batch) is list and batch for batch in out)
    assert out[0] is not out[1]
    assert all(x is y for x, y in zip(out[0], rows[:2]))
    assert all(x is y for x, y in zip(out[1], rows[2:]))


def test_rectangular_padded_size_boundary_and_split():
    exact = [{"span": (0, 2)}, {"span": (0, 2)}]
    assert list(batches(exact, batch_size=2, max_cells=4)) == [exact]
    rows = [{"span": (0, 1)}, {"span": (0, 4)}]
    assert list(batches(rows, batch_size=2, max_cells=5)) == [[rows[0]], [rows[1]]]


def test_all_zero_spans_count_as_width_one_with_last_partial():
    rows = [{"id": i, "span": (0, 0)} for i in range(5)]
    out = list(batches(rows, batch_size=2, max_cells=2))
    assert [len(batch) for batch in out] == [2, 2, 1]
    assert out[-1] == [rows[-1]]
    assert all(batch for batch in out)


def test_empty_iterable_yields_nothing_at_valid_limit_boundaries():
    assert list(batches([], batch_size=1, max_cells=1)) == []
    assert list(batches([], batch_size=64, max_cells=262144)) == []


def test_single_row_width_boundary_is_accepted():
    row = {"span": (0, 4096)}
    assert list(batches([row], batch_size=1, max_cells=4096)) == [[row]]
    zero = {"span": (0, 0)}
    assert list(batches([zero], batch_size=64, max_cells=1)) == [[zero]]


def test_full_batch_yields_without_reading_next_row():
    rows = [{"span": (0, 0)}, {"span": (0, 0)}]
    pulled = []

    def source():
        for row in rows:
            pulled.append(row)
            yield row

    it = batches(source(), batch_size=1, max_cells=1)
    first = next(it)
    assert first == [rows[0]]
    assert first[0] is rows[0]
    assert pulled == [rows[0]]


def test_at_most_one_pending_row_and_lazy_consumption():
    rows = [{"span": (0, 0)}, {"span": (0, 2)}, {"span": (0, 3)}, {"span": (0, 1)}]
    pulled = []

    def source():
        for row in rows:
            pulled.append(row)
            yield row

    it = batches(source(), batch_size=64, max_cells=6)
    first = next(it)
    assert first == rows[:2]
    assert pulled == rows[:3]


@pytest.mark.parametrize(
    "batch_size,max_cells",
    [
        (0, 1),
        (65, 1),
        (True, 1),
        (1.0, 1),
        (1, 0),
        (1, 262145),
        (1, True),
        (1, 1.0),
    ],
)
def test_invalid_limits_raise_value_error(batch_size, max_cells):
    with pytest.raises(ValueError):
        list(batches([], batch_size=batch_size, max_cells=max_cells))


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        {},
        {"span": None},
        {"span": (0,)},
        {"span": (0, 1, 2)},
        {"span": [0, 1]},
        {"span": (True, 2)},
        {"span": (0, 1.0)},
        {"span": (-1, 2)},
        {"span": (2, 1)},
    ],
)
def test_malformed_or_missing_row_raises_value_error(bad):
    with pytest.raises(ValueError):
        list(batches([bad], batch_size=1, max_cells=262144))


@pytest.mark.parametrize(
    "span,max_cells",
    [
        ((0, 4097), 262144),
        ((0, 100), 99),
    ],
)
def test_single_row_width_over_limit_raises_value_error(span, max_cells):
    with pytest.raises(ValueError):
        list(batches([{"span": span}], batch_size=1, max_cells=max_cells))
