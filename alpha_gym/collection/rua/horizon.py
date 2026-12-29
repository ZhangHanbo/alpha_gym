"""Host-side analysis of authored operation dependencies and measured transitions.

Order constraints and causal dependencies carry different information. An
ordered list can be long even when it repeats just one manipulation skill.
"""

from __future__ import annotations

from collections import Counter

from ..harness.adapters import restock_order, service_order
from ..planning.handoffs import program
from ..tasks.restock import REFERENCE as RESTOCK
from ..tasks.service import REFERENCE as SERVICE


def structure(task):
    """Ground the actual symbolic plan and trace writers of required facts."""
    if task not in (SERVICE, RESTOCK):
        raise ValueError("No registered long task")
    kitchen = task == RESTOCK
    stations: tuple[str, ...]
    if kitchen:
        items, stations, bins = restock_order.ITEMS, restock_order.STATIONS, restock_order.BINS
        route = list(restock_order.route())
    else:
        items, stations, bins = service_order.BOWLS, service_order.CHECKPOINTS, service_order.FINISH
        route = list(service_order.route())
    problem = program(items, stations, bins, route, close=kitchen)
    last_writer = dict.fromkeys(problem.initial, 0)
    stages = []
    depths = [0]
    edges = 0
    ordering = 0
    for index, op in enumerate(problem.operators, 1):
        if not op.requires <= last_writer.keys():
            raise ValueError("Unsatisfied manipulation preconditions")
        required = [fact for fact in sorted(op.requires) if last_writer[fact]]
        prior = [
            dict(stage=last_writer[fact], predicate=["completed"] if fact[0] == "completed" else list(fact))
            for fact in required
        ]
        causal = [last_writer[fact] for fact in required if fact[0] != "completed"]
        edges += len(causal)
        ordering += len(prior) - len(causal)
        depths.append(1 + max((depths[k] for k in causal), default=0))
        if index <= len(route):
            obj, source, destination = route[index - 1]
            effect = f"on({obj},{destination})"
            skill = "pick_place"
        else:
            obj, source, destination = "drawer", "opened", "closed"
            effect = "native"
            skill = "close_drawer"
        stages.append(
            dict(
                stage=index,
                skill=skill,
                object=obj,
                source=source,
                destination=destination,
                effect=effect,
                prerequisites=prior,
            )
        )
        for fact in op.deletes:
            last_writer.pop(fact, None)
        for fact in op.adds:
            last_writer[fact] = index
    if not problem.goal <= last_writer.keys():
        raise ValueError("Operation sequence did not satisfy the symbolic goal")
    return dict(
        effects=len(stages),
        skill_counts=dict(Counter(s["skill"] for s in stages)),
        movable_objects=len(items),
        placement_sites=len(stations) + len(bins),
        state_dependencies=edges,
        ordered_dependencies=ordering,
        state_chain_length=max(depths),
        stages=stages,
    )


class Transitions:
    """Record onset and support during the next ten observations, on one clock.

    No extrapolation after a terminal contact. A missing observation is
    different from an observed loss of support.
    """

    def __init__(self, task):
        self.stages = structure(task)["stages"]
        items = {s["object"] for s in self.stages if s["skill"] == "pick_place"}
        slots = {s["destination"] for s in self.stages if s["skill"] == "pick_place"}
        self.supports = {f"on({obj},{slot})": obj for obj in items for slot in slots}
        self.events: list[dict] = []
        self.tick = 0
        self.measured: bool | None = None
        self.previous: set[str] = set()

    def update(self, step, completed, native, supported):
        if (
            type(step) is not int
            or step != self.tick + 1
            or type(completed) is not int
            or completed not in (len(self.events), len(self.events) + 1)
            or completed > len(self.stages)
            or type(native) is not bool
        ):
            raise ValueError("Invalid ordered event")
        self.tick = step
        if self.measured is None:
            self.measured = supported is not None
        if self.measured != (supported is not None):
            raise ValueError("Intermittent support evidence")
        if supported is not None and (
            not isinstance(supported, list)
            or any(not isinstance(name, str) or name not in self.supports for name in supported)
            or len({self.supports[name] for name in supported}) != len(supported)
        ):
            raise ValueError("Invalid or conflicting support evidence")
        facts = set(supported or ())
        if native:
            facts.add("native")
        if self.measured:
            for event in reversed(self.events):
                if step - event["step"] > 10:
                    break
                if event["effect"] != "native":
                    event["following_steps"] += 1
                    event["supported_steps"] += int(event["effect"] in facts)
        if completed > len(self.events):
            expected = self.stages[completed - 1]["effect"]
            if (self.measured or expected == "native") and (
                expected not in facts or expected in self.previous
            ):
                raise ValueError("No new physical effect at the declared transition")
            self.events.append(
                dict(
                    step=step,
                    stage=completed,
                    effect=expected,
                    following_steps=0 if self.measured and expected != "native" else None,
                    supported_steps=0 if self.measured and expected != "native" else None,
                )
            )
        self.previous = facts

    def finish(self, steps):
        if len(self.events) != len(self.stages) or steps != self.tick or self.events[-1]["step"] != steps:
            raise ValueError("Incomplete ordered trajectory")
        if "native" not in self.previous:
            raise ValueError("Missing terminal native condition")
        if self.measured:
            last = {s["object"]: s["effect"] for s in self.stages}
            if not set(last.values()) <= self.previous:
                raise ValueError("Lost a required final placement")
        return self.events
