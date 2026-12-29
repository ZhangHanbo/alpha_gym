"""Compare paired validation trials. Task IDs and outcomes stay on the evaluator side."""

from __future__ import annotations

from collections import defaultdict
from math import sqrt


def wilson(wins, total):
    if not total:
        return 0.0, 1.0
    p = wins / total
    z = 1.959963984540054
    mid = p + z * z / (2 * total)
    radius = z * sqrt((p * (1 - p) + z * z / (4 * total)) / total)
    return max(0.0, (mid - radius) / (1 + z * z / total)), min(1.0, (mid + radius) / (1 + z * z / total))


def summarize(trials):
    wins = [t for t in trials if t["success"] and t.get("qualified", False)]
    groups = defaultdict(list)
    for t in trials:
        groups[t["group"]].append(t)
    rates = {
        k: sum(t["success"] and t.get("qualified", False) for t in v) / len(v) for k, v in groups.items()
    }
    return dict(
        wins=len(wins),
        trials=len(trials),
        interval=wilson(len(wins), len(trials)),
        groups=rates,
        worst=min(rates.values(), default=0.0),
        reuse=[len({t.get(k) for t in wins}) for k in ("parent", "robot", "object")],
        recoveries=sum(t.get("recovered", False) for t in wins),
        mean_cost=sum(t.get("steps", 0) + t.get("calls", 0) + t.get("inferences", 0) * 10 for t in wins)
        / max(1, len(wins)),
    )


def rank(paired):
    if not paired:
        return []
    keys = None
    scored = []
    for program, trials in paired.items():
        scenes = {(r["case"], r["reset"], r["group"]) for r in trials}
        if len(scenes) != len(trials) or (keys is not None and keys != scenes):
            raise ValueError("Unpaired or duplicate comparison")
        keys = scenes
        score = summarize(trials)
        if score["wins"]:
            scored.append(dict(id=program, **score))
    # Break overlapping confidence intervals by robustness, transfer, recovery, then cost.
    top = max((s["interval"][0] for s in scored), default=0)
    return sorted(
        scored,
        key=lambda s: (
            s["interval"][1] >= top,
            s["worst"],
            s["reuse"],
            s["recoveries"],
            -s["mean_cost"],
            s["interval"][0],
        ),
        reverse=True,
    )
