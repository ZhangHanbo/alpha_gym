"""Diagnostic development kitchens have no production or evaluation identity."""

import pytest

from alpha_gym.data_engine.cases import frozen_kitchens
from alpha_gym.data_engine.tasks.manifest import _kitchens, _record
from alpha_gym.data_engine.tasks.upstream import admission, references
from tools.rua.kitchen_development import diagnostic_case


@pytest.mark.parametrize("task", ["OpenFridgeDrawer", "TurnOnStove", "CloseDrawer", "StartCoffeeMachine"])
def test_extra_development_design_separates_layouts_and_seeds(task):
    ref = "robocasa365/" + task
    reserved = {_record(ref, i, "train")["case"]["options"]["layout_id"] for i in range(24)}
    withheld = {layout for layout, _ in _kitchens(task, True)}
    keys = set()
    partitions = []
    for holdout in [False, True]:
        seen = set()
        for index in [*range(50), 4095]:
            case = diagnostic_case(task, index, holdout=holdout)
            assert case.split == "pretrain" and case.task_id == task
            assert case.instance is None and case.protocol_id is None
            assert 2_012_000_000 <= case.seed < 2_020_000_000
            assert case.seed not in keys and case.seed not in frozen_kitchens()
            keys.add(case.seed)
            seen.add(case.options["layout_id"])
            assert case.record() == diagnostic_case(task, index, holdout=holdout).record()
        assert len(seen) > 2
        assert not seen & (reserved | withheld)
        partitions.append(seen)
    assert not partitions[0] & partitions[1]


@pytest.mark.parametrize("index", [True, 0.5, -1, 4096])
def test_reject_invalid_stripe(index):
    with pytest.raises(ValueError):
        diagnostic_case("TurnOnStove", index)


def test_target_kitchens_stay_excluded():
    task = next(ref.split("/")[1] for ref in references("robocasa365") if not admission(ref)["training"])
    with pytest.raises(ValueError):
        diagnostic_case(task, 0)
