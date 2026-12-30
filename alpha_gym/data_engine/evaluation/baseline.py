"""Recount the sealed v2 pilot campaign without regenerating or relabeling it."""

from collections import defaultdict
from pathlib import Path

from ..datasets.verify import verify
from ..failures import recovery_evidence
from ..util import digest, read, rows
from .report import discover


def baseline(root):
    root = Path(root)
    paths = discover([p / "production" for p in [*root.glob("final*"), root / "clear-checked"]])
    sequences = defaultdict(set)
    keys = set()
    receipts = []
    wins = decisions = calls = steps = opportunities = recovered = 0
    for path in paths:
        result = verify(path)
        meta = read(path / "metadata.json")
        key = meta["row"]["id"]
        if key in keys or not result["public_only"] or result["phase"] != "collection":
            raise ValueError("The historical campaign requires distinct public collections")
        keys.add(key)
        receipts.append(result["digest"])
        wins += result["success"]
        decisions += result["decisions"]
        calls += result["calls"]
        steps += result["steps"]
        seq = tuple(c["tool"] for c in rows(path / "public/calls.jsonl") if c["parent_call_id"] is None)
        sequences[meta["row"]["task_ref"]].add(seq)
        evidence = recovery_evidence(path, result)
        opportunities += evidence["opportunity"]
        recovered += bool(evidence["recovered"])
    released = root / "campaign/qualified"
    labels = list(rows(released / "samples.jsonl"))
    sizes = [len(list(rows(p / "decisions.jsonl"))) for p in released.glob("sample-*")]
    return dict(
        attempts=len(keys),
        wins=wins,
        decisions=decisions,
        calls=calls,
        steps=steps,
        verified_receipts=digest(sorted(receipts)),
        released=len(sizes),
        labels=len(labels),
        single_decision=sizes.count(1),
        recoveries=recovered,
        opportunities=opportunities,
        identical_sequences=sum(len(s) == 1 for s in sequences.values()),
        tasks=len(sequences),
    )
