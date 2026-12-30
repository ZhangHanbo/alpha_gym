"""All upstream task identities are visible. Goal expansion and split admission are independent."""

from collections import Counter

import pytest

from alpha_gym.data_engine.planning.bddl_bindings import bind_dish
from alpha_gym.data_engine.planning.goals import atoms, ground, needs, truth
from alpha_gym.data_engine.planning.methods import compile_methods
from alpha_gym.data_engine.tasks.upstream import admission, definition, environments, references, summary


def test_upstream_footprint_and_catalog_separation():
    stats = summary()
    assert (stats["upstream"], stats["native"], stats["training"]) == (1671, 755, 656)
    report = stats["environments"]
    assert report["robocasa365"]["kitchens"] == {"pretrain": 814237, "target": 3166}
    assert report["behavior_1k"]["scenes"] == 51 and report["behavior_1k"]["matches"] == 11321
    assert len(report["behavior_1k"]["no_scene"]) == 7
    assert len(report["behavior_1k"]["challenge_overrides"]) == 7
    assert not list(environments("behavior_1k/setting_mousetraps", "knowledge_base"))
    assert list(environments("behavior_1k/setting_mousetraps", "challenge"))
    assert not admission("behavior_1k/adding_chemicals_to_hot_tub")["training"]
    assert all(
        i["layout"] > 10 and i["style"] > 10 for i in environments("robocasa365/CloseDrawer", "pretrain")
    )
    with pytest.raises(ValueError):
        admission("libero_classic/unknown")


def test_every_native_formula_compiles_or_requires_real_wildcard_binding():
    statuses = Counter()
    for ref in references():
        recipe = compile_methods(ref)
        assert recipe["native_check_required"]
        statuses[recipe["status"]] += 1
        if recipe["status"] == "requires_scene_binding":
            assert not recipe["methods"]
            wild = {s: [s[:-1] + "99"] for s in recipe["wildcards"]}
            recipe = compile_methods(ref, wildcards=wild)
        assert recipe["methods"]
        assert all(all(route for route in m["alternatives"]) for m in recipe["methods"])
        if "goal" in recipe:
            assert truth(recipe["goal"], {}) is None
    assert statuses == {"candidates": 1653, "requires_scene_binding": 18}


def test_native_binding_handles_reordered_tasks_and_unscored_clauses():
    assert bind_dish("libero_pro/libero_goal_swap/3").goal == "inside"
    assert bind_dish("libero_pro/libero_goal_task/3") is None
    assert bind_dish("libero_pro/libero_goal_task/0").level == "bottom"
    assert bind_dish("libero_pro/libero_goal_object/0").cabinet == "yellow_cabinet_1"
    assert bind_dish("libero_pro/libero_spatial_task/1").bowl == "akita_black_bowl_2_main"
    loading = compile_methods("behavior_1k/loading_the_car")
    assert loading["unscored"] == [["not", ["open", "?car.n.01_1"]]]
    assert all(m["predicate"] != "open" for m in loading["methods"])
    returned = definition("behavior_1k/turning_on_radio")
    returned["problem"].clear()
    assert definition("behavior_1k/turning_on_radio")["problem"]


def test_quantifiers_exact_counts_negation_and_implication():
    problem = dict(
        objects=["a", "b", "c", "-", "item"], goal=["forn", ["2"], ["?x", "-", "item"], ["p", "?x"]]
    )
    goal = ground(problem)
    known = {("p", "a"): True, ("p", "b"): True}
    assert truth(goal, known) is None
    assert list(needs(goal, known)) == [(("p", "c"), False)]
    assert truth(goal, {**known, ("p", "c"): True}) is False
    assert truth(goal, {**known, ("p", "c"): False}) is True
    pair = ground(dict(objects=[], goal=["imply", ["p", "a"], ["not", ["p", "b"]]]))
    assert truth(pair, {("p", "a"): False}) is True
    assert truth(pair, {("p", "a"): True}) is None
    assert truth(pair, known) is False
    with pytest.raises(ValueError):
        truth(goal, {("p", "a"): 1})
    with pytest.raises(ValueError):
        ground(problem, max_nodes=2)


def test_forpairs_matches_bddl_row_and_column_coverage():
    problem = dict(
        objects=["a", "b", "-", "book", "x", "y", "-", "box"],
        goal=["forpairs", ["?b", "-", "book"], ["?x", "-", "box"], ["inside", "?b", "?x"]],
    )
    goal = ground(problem)
    assert len(atoms(goal)) == 4
    facts = {("inside", "a", "x"): True, ("inside", "b", "x"): True}
    assert truth(goal, facts) is None
    assert truth(goal, {**facts, ("inside", "a", "y"): False, ("inside", "b", "y"): False}) is False
    assert truth(goal, {**facts, ("inside", "b", "y"): True}) is True
