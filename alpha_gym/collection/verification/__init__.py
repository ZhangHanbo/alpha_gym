"""Private trajectory verification. Does not inject feedback into public observations."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

_SIGNATURES = {
    "native": (),
    "aligned": (),
    "safe": (),
    "intact": ("movable",),
    "open": ("articulated_container",),
    "closed": ("articulated_container",),
    "inside": ("movable", "articulated_container"),
    "on": ("movable", "support"),
    "pushed": ("movable",),
}


def predicate(expression, roles):
    """Validate a typed literal without evaluating executable text."""
    match = re.fullmatch(r"!?([a-z_]+)(?:\(([a-z_]+(?:,[a-z_]+)*)\))?", expression)
    if match is None:
        raise ValueError(f"Invalid literal {expression!r}")
    name, arglist = match.groups()
    arguments = arglist.split(",") if arglist else []
    if _SIGNATURES.get(name) != tuple(roles.get(arg) for arg in arguments):
        raise ValueError(f"Unknown predicate or unbound/incompatible role in {expression!r}")
    return expression.removeprefix("!")


@dataclass(frozen=True)
class Verdict:
    initialization: bool
    goal: bool
    constraint: bool
    process: bool

    @property
    def success(self):
        return all(asdict(self).values())


class Verifier:
    """Check every tick. One frame cannot establish two ordered stages."""

    def __init__(self, task):
        self.task = task
        if not task["initial"] or not task["goal"]:
            raise ValueError("Expected initial and goal predicates")
        self.required = {
            predicate(literal, task["roles"])
            for field in ("initial", "goal", "process", "constraints")
            for literal in task[field]
        }
        self.index = 0
        self.steps = 0
        self.valid = False
        self.safe = True

    def check(self, facts):
        if any(type(facts.get(key)) is not bool for key in self.required):
            raise ValueError("Missing or invalid physical evidence")

        def holds(expression):
            return facts[expression.removeprefix("!")] != expression.startswith("!")

        goal = all(map(holds, self.task["goal"]))
        if not self.steps:
            self.valid = all(map(holds, self.task["initial"])) and not goal
        self.safe &= all(map(holds, self.task["constraints"]))
        stages = self.task["process"]
        if self.steps and self.index < len(stages) and holds(stages[self.index]):
            self.index += 1
        if self.task["verifier"] == "drawer_then_placement/v1" and self.index:
            # The author requires the drawer to stay open once opened.
            self.safe &= holds("open(drawer)")
        self.steps += 1
        return Verdict(self.valid, goal, self.safe, self.index == len(stages))


def check_examples(task, cases):
    """Test a candidate verifier on independent labeled evidence before any registration.

    These tests cannot certify physical reachability. Actual execution is checked
    independently by the host.
    """
    expected = {
        "reference": True,
        "alternative": True,
        "noop": False,
        "reset": False,
        "near_miss_1": False,
        "near_miss_2": False,
        "transient": False,
        "penetration": False,
    }
    if set(cases) != set(expected):
        raise ValueError("Incomplete independent verifier test suite")
    results = {}
    for name, desired in expected.items():
        frames = cases[name]
        if not frames or (name != "reset" and len(frames) < 2):
            raise ValueError("Incomplete trajectory")
        verifier = Verifier(task)
        observed = [verifier.check(frame) for frame in frames]
        results[name] = (
            observed[0].initialization and not observed[0].success and observed[-1].success == desired
        )
    # Negative controls must exercise the condition they claim to test. Merely
    # repeating an idle trace under many different labels provides no evidence.
    if task["verifier"] == "drawer_then_placement/v1":
        results["noop"] &= all(frame == cases["noop"][0] for frame in cases["noop"])
        results["alternative"] &= cases["alternative"] != cases["reference"]
        for name in ("near_miss_1", "near_miss_2"):
            results[name] &= any(f["open(drawer)"] or f["native"] for f in cases[name])
        results["near_miss_2"] &= cases["near_miss_2"] != cases["near_miss_1"]
        transient = cases["transient"]
        results["transient"] &= any(f["native"] and f["open(drawer)"] for f in transient[:-1])
        results["transient"] &= not (transient[-1]["native"] and transient[-1]["open(drawer)"])
        results["penetration"] &= any(not f["safe"] for f in cases["penetration"])
    if task["verifier"] == "aligned_language/v1":
        results["noop"] &= all(frame == cases["noop"][0] for frame in cases["noop"])
        results["alternative"] &= cases["alternative"] != cases["reference"]
        for name in ("near_miss_1", "near_miss_2"):
            results[name] &= cases[name][-1]["native"] and any(not f["aligned"] for f in cases[name])
        results["near_miss_2"] &= cases["near_miss_2"] != cases["near_miss_1"]
        results["transient"] &= any(f["native"] for f in cases["transient"][:-1])
        results["transient"] &= not cases["transient"][-1]["native"]
        results["penetration"] &= any(not f["safe"] for f in cases["penetration"])
    return results
