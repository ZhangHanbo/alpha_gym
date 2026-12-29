"""Typed order and vacancy constraints for repeated handling of distinct objects."""

from __future__ import annotations

from .symbolic import Operator, Problem


def program(items, stations, bins, route, *, close=False):
    """Each placement consumes an empty station. Only the previous effect unlocks the next move."""
    objects = {"panda": "actuator"}
    objects.update({b: "item" for b in items})
    objects.update({s: "slot" for s in (*stations, *bins)})
    initial = {("free", "panda"), *(("vacant", s) for s in (*stations, *bins))}
    for name in items:
        initial.add(("available", name))
    goals: set[tuple[str, ...]] = set()
    operators = []
    for i, (bowl, source, target) in enumerate(route):
        stage = f"stage{i}"
        objects[stage] = "stage"
        start = ("available", bowl) if source == bowl else ("placed", bowl, source)
        end = ("placed", bowl, target)
        need = {start, ("free", "panda"), ("vacant", target)}
        if i:
            need.add(("completed", f"stage{i - 1}"))
        effects = {end, ("completed", stage)}
        if source != bowl:
            effects.add(("vacant", source))
        if target in bins:
            goals.add(end)
        operators.append(
            Operator(
                f"serve_{bowl}_{target}",
                frozenset(need),
                frozenset(effects),
                frozenset({start, ("vacant", target)}),
            )
        )
    if close:
        objects["drawer"] = "drawer"
        initial.add(("opened", "drawer"))
        finish = ("closed", "drawer")
        operators.append(
            Operator(
                "close_drawer",
                frozenset(goals | {("opened", "drawer")}),
                frozenset({finish}),
                frozenset({("opened", "drawer")}),
            )
        )
        goals.add(finish)
    return Problem(objects, frozenset(initial), frozenset(goals), tuple(operators))
