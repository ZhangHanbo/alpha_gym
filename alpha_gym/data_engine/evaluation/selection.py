"""Reconstruct candidate screening, matched validation and cost from sealed raw attempts."""

from __future__ import annotations

from ..cases import example
from ..datasets.verify import verify
from ..planning.backtracking import _evidence
from ..planning.optimization import rank
from ..util import digest, read, rows


def audit_selection(root, lock, inventory):
    """Use every candidate in execution order, including rejected programs and failures."""
    root = root.resolve()
    candidates = read(root / "candidates.json")
    if not 1 <= len(candidates) <= 8 or any(digest(v) != k for k, v in candidates.items()):
        raise ValueError("Invalid search candidates")
    trials: dict[str, list[dict]] = {}
    active = []
    expected = set()
    for ordinal in range(4, 24):
        if ordinal == 8:
            active = [k for k, group in trials.items() if any(t["success"] for t in group)]
        row = example(lock["task"], ordinal)
        audited = inventory[row["id"]]
        for index in range(len(candidates) if ordinal < 8 else len(active)):
            path = root / "episodes" / row["id"] / f"{index:02d}"
            expected.add(path)
            result = verify(path)
            key = result["program"]
            if ordinal == 4:
                if key not in candidates or key in trials:
                    raise ValueError("Candidate identity mismatch")
                active.append(key)
                trials[key] = []
            if (
                key != active[index]
                or result["phase"] != row["role"]
                or result["case"] != row["id"]
                or result["profile"] != lock["program"]["profile"]
                or not result["qualified"]
                or result["reset"] != audited["reset"]
                or digest(next(rows(path / "private/world.jsonl"))["world"]) != audited["reset"]
                or read(path / "audit.json")["fingerprint"] != audited["fingerprint"]
                or (path / "failure.json").exists()
            ):
                raise ValueError("Search evidence disagrees with the registered cohort")
            trials[key].append(_evidence(path, result, row))
    if expected != {p.parent for p in (root / "episodes").rglob("metadata.json")}:
        raise ValueError("Unscheduled search attempt")
    ranking = rank({k: trials[k][4:] for k in active})
    if (
        not ranking
        or digest(ranking) != digest(lock["ranking"])
        or digest(trials[ranking[0]["id"]]) != digest(lock["evidence"])
        or digest(trials) != digest(read(root / "trials.json"))
        or digest(ranking) != digest(read(root / "ranking.json"))
    ):
        raise ValueError("Frozen selection cannot be reproduced from raw episodes")
    attempts = [t for group in trials.values() for t in group]
    return dict(
        trials_digest=digest(trials),
        candidates=len(candidates),
        validated=len(active),
        attempts=len(attempts),
        successes=sum(t["success"] for t in attempts),
        steps=sum(t["steps"] for t in attempts),
        calls=sum(t["calls"] for t in attempts),
        inferences=sum(t["inferences"] for t in attempts),
    )
