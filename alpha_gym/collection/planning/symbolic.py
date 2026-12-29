"""Bounded, lazy search over typed STRIPS facts and native geometry streams.

The compiled domain is ground STRIPS. Each operator is already bound to a legal
combination of objects. Facts, operator instances and witness paths stay private.
"""

from __future__ import annotations

import heapq
import re
from dataclasses import dataclass, field
from itertools import count, islice
from typing import Any

Fact = tuple[str, ...]
Facts = frozenset[Fact]

# Entity names must be PDDL tokens. No native names in the public program.
SIGNATURES = {
    "available": ("item",),
    "vacant": ("slot",),
    "completed": ("stage",),
    "pending": ("stage",),
    "placed": ("item", "slot"),
    "free": ("actuator",),
    "clear": ("drawer",),
    "blocked": ("drawer", "item"),
    "closed": ("drawer",),
    "opened": ("drawer",),
    "panel_open": ("hinged_fixture",),
    "panel_closed": ("hinged_fixture",),
    "centered": ("hinged_fixture",),
    "turned_left": ("hinged_fixture",),
    "turned_right": ("hinged_fixture",),
    "hot": ("temperature_valve",),
    "cold": ("temperature_valve",),
    "initial_setting": ("thermostat",),
    "increased": ("thermostat",),
    "decreased": ("thermostat",),
    "inside": ("item", "drawer"),
    "on": ("item", "surface"),
    "activated": ("switch",),
    "inactive": ("switch",),
}


@dataclass(frozen=True)
class Operator:
    name: str
    requires: Facts
    adds: Facts
    deletes: Facts = frozenset()
    # Non-negative cost estimates favor short reaches and spare handoffs.
    cost: float = 1.0


@dataclass(frozen=True)
class Problem:
    objects: dict[str, str]
    initial: Facts
    goal: Facts
    operators: tuple[Operator, ...]

    def __post_init__(self):
        names = [op.name for op in self.operators]
        if not self.goal or len(names) != len(set(names)):
            raise ValueError("Missing goals or duplicate operators")
        for name in [*self.objects, *names]:
            if not re.fullmatch("[a-z][a-z0-9_-]*", name):
                raise ValueError("Invalid PDDL identifier")
        if not set(self.objects.values()) <= {t for types in SIGNATURES.values() for t in types}:
            raise ValueError("Unknown object type")
        facts = self.initial | self.goal
        for op in self.operators:
            if not 0 < op.cost < float("inf") or op.adds & op.deletes:
                raise ValueError("Invalid grounded operator")
            facts |= op.requires | op.adds | op.deletes
        for fact in facts:
            if not fact or SIGNATURES.get(fact[0]) != tuple(self.objects.get(x) for x in fact[1:]):
                raise ValueError(f"Ill-typed atom {fact}")

    def pddl(self):
        def atom(fact):
            return "(" + " ".join(fact) + ")"

        def clause(facts):
            return " ".join(map(atom, sorted(facts)))

        predicates = []
        for name, types in SIGNATURES.items():
            params = " ".join(f"?arg{i} - {t}" for i, t in enumerate(types))
            predicates.append(f"({name} {params})")
        types_str = " ".join(sorted({t for types in SIGNATURES.values() for t in types}))
        constants = " ".join(f"{key} - {value}" for key, value in sorted(self.objects.items()))
        domain = [
            "(define (domain manipulation)",
            " (:requirements :strips :typing)",
            f" (:types {types_str})",
            f" (:constants {constants})",
            " (:predicates " + " ".join(predicates) + ")",
        ]
        for op in self.operators:
            removed = " ".join(f"(not {atom(f)})" for f in sorted(op.deletes))
            domain.extend(
                [
                    f" (:action {op.name} :parameters ()",
                    f"  :precondition (and {clause(op.requires)})",
                    f"  :effect (and {clause(op.adds)} {removed}))",
                ]
            )
        problem = (
            "(define (problem episode) (:domain manipulation)\n"
            f" (:init {clause(self.initial)})\n (:goal (and {clause(self.goal)})))"
        )
        return dict(domain="\n".join(domain + [")"]), problem=problem)


@dataclass
class SearchStats:
    expansions: int = 0
    queries: int = 0
    cache_hits: int = 0
    infeasible: list[dict] = field(default_factory=list)
    exhausted_budget: bool = False


def search(problem: Problem, ground, *, stats: SearchStats, limit=3, max_expansions=256, cache_key=None):
    """Best-first task search with lazy binding and prefix-sensitive no-goods.

    ground(op, prefix) can return several (or zero) configurations. Its cache
    keys include prior bindings since a drawer pull or a regrasp changes subsequent
    IK and collision constraints. Backends may instead supply a sufficient geometric
    state key. Do not share such caches across resets or dynamic rollouts.
    """
    if min(limit, max_expansions) < 1:
        raise ValueError("Positive search budget required")
    queue: list[tuple[Any, ...]] = []
    serial = count()
    cache: dict[tuple, tuple] = {}
    results: list[tuple[tuple[str, ...], tuple]] = []

    def push(state, cost, prefix, path, visited, pending=None):
        child = state if pending is None else (state - pending.deletes) | pending.adds
        # Weighted unsatisfied goal count. This is a search order, not an optimality guarantee.
        priority = cost + 2 * len(problem.goal - child)
        heapq.heappush(
            queue,
            (priority, int(pending is not None), next(serial), state, cost, prefix, path, visited, pending),
        )

    push(problem.initial, 0.0, (), (), {problem.initial})
    while queue and len(results) < limit:
        if stats.expansions >= max_expansions:
            stats.exhausted_budget = True
            break
        _, _, _, state, cost, prefix, path, visited, pending = heapq.heappop(queue)
        stats.expansions += 1
        if pending is not None:
            key = (path, pending.name) if cache_key is None else cache_key(pending, prefix)
            if key not in cache:
                stats.queries += 1
                cache[key] = tuple(islice(ground(pending, prefix), limit))
                if not cache[key]:
                    stats.infeasible.append(dict(prefix=path, operator=pending.name))
            else:
                stats.cache_hits += 1
            child = (state - pending.deletes) | pending.adds
            for i, binding in enumerate(cache[key]):
                push(child, cost, prefix + (binding,), path + ((pending.name, i),), visited | {child})
        elif problem.goal <= state:
            results.append((tuple(name for name, _ in path), prefix))
        else:
            for op in problem.operators:
                if op.requires <= state and ((state - op.deletes) | op.adds) not in visited:
                    push(state, cost + op.cost, prefix, path, visited, op)
    return results
