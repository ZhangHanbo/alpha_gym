"""Deterministic production slots must be independently reconstructible and never use test resets."""

from copy import deepcopy

import pytest

from alpha_gym.data_engine.cases import frozen_kitchens, validate
from alpha_gym.data_engine.tasks.manifest import _kitchens, _record


@pytest.mark.parametrize(
    "ref",
    [
        "libero_classic/libero_goal/0",
        "libero_pro/libero_goal_swap/8",
        "robocasa365/CloseDrawer",
        "robocasa365/PickPlaceCounterToDrawer",
    ],
)
def test_stream_scale_and_disjointness(ref):
    from alpha_gym.data_engine.tasks.production import production_row

    rows = [production_row(ref, i) for i in (*range(80), 999, 1000, 10_000_000, 99_999_999)]
    assert len({r["id"] for r in rows}) == len(rows)
    cases = [validate(r) for r in rows]
    assert all(c.protocol_id is None and c.instance is None for c in cases)
    assert len({c.seed for c in cases}) == len(cases)
    assert all(2_012_000_000 <= c.seed < 2**31 for c in cases)
    assert all(r["role"] == "production" and r["track"] == "train" for r in rows)
    if ref.startswith("robocasa"):
        task = ref.split("/")[1]
        held = {l for l, _ in _kitchens(task, True)}
        assert all(
            c.split == "pretrain" and c.options["layout_id"] not in held and c.seed not in frozen_kitchens()
            for c in cases
        )
        assert len({r["scene_template"] for r in rows[:80]}) == 80
    else:
        assert all(c.options["init_mode"] == "seeded" for c in cases)
    for field, value in (("role", "test_scene"), ("ordinal", 7), ("case", _record(ref, 24, "train")["case"])):
        with pytest.raises(ValueError):
            validate(dict(deepcopy(rows[0]), **{field: value}))
    assert production_row(ref, 0) == rows[0]


def test_finite_instances_do_not_cycle_or_enter_heldout():
    from alpha_gym.data_engine.tasks.production import production_row

    ref = "behavior_1k/turning_on_radio"
    cases = [validate(production_row(ref, i)) for i in range(232)]
    assert len({c.instance for c in cases}) == 232
    assert all(c.split == "train" and c.seed == 0 for c in cases)
    assert not {c.instance for c in cases} & {validate(_record(ref, i, "train")).instance for i in range(28)}
    with pytest.raises(ValueError):
        production_row(ref, 232)


@pytest.mark.parametrize("index", [-1, False, 1.0, 100_000_000])
def test_stream_rejects_invalid_index(index):
    from alpha_gym.data_engine.tasks.production import production_row

    with pytest.raises(ValueError):
        production_row("libero_classic/libero_goal/0", index)
