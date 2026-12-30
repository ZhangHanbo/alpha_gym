"""Evidence at a common failed decision, independent of the matched route score."""

from __future__ import annotations

from pathlib import Path

from ..datasets.turns import aligned
from ..datasets.verify import require, verify
from ..failures import comparable, comparison
from ..util import digest, read, rows
from .recovery import tracking_evidence


def failure_prefix(path, end_step):
    """Include the failed action and resulting state, even when it was the last turn."""
    from itertools import islice

    chain = ""
    for name, count in (
        ("public/observations", end_step + 1),
        ("private/world", end_step + 1),
        ("public/actions", end_step),
        ("private/effects", end_step),
    ):
        seen = 0
        for event in islice(rows(path / f"{name}.jsonl"), count):
            if name == "public/observations":
                event.pop("time_ns", None)
            chain = digest([chain, name, event])
            seen += 1
        require(seen == count, "Incomplete failure prefix")
    depth = [c for c in rows(path / "public/calibration.jsonl") if c["step"] <= end_step]
    return digest([chain, depth])


def inspect_failure(source, base):
    """The intervention ID is host-side. Only a measured, public failure permits comparison."""
    original = verify(source)
    key = source.name
    incident = tracking_evidence(source, original)
    require(incident["opportunity"], "No verified failed tracking segment")
    details: dict[str, dict] = {}
    prefixes = {}
    branches = base / "branches" / key
    for strategy in ("retry", "adjust", "replan"):
        path = branches / strategy
        if not (path / "result.json").exists():
            details[strategy] = dict(status="error" if (path / "failure.json").exists() else "missing")
            continue
        try:
            result = verify(path)
            require(result["phase"] == "branch" and not result["qualified"], "Invalid branch origin")
            outcome = tracking_evidence(path, result, parent=source)
            require(outcome["opportunity"], "No antecedent failure")
            prefixes[strategy] = comparison(path, result)
            details[strategy] = dict(
                status=result["status"],
                steps=result["steps"],
                success=result["success"],
                corrected=outcome["moved"],
                resolved=outcome["resolved"],
                recovered=bool(outcome["recovered"]),
            )
        except (TypeError, OSError, KeyError, ValueError, IndexError, StopIteration) as exc:
            details[strategy] = dict(status="error", reason=str(exc)[:200])
    matched = [
        name for name in ("adjust", "replan") if comparable(prefixes.get("retry", ()), prefixes.get(name, ()))
    ]
    # Confirm an independent run issued the same requests at each step through the failure,
    # including all sensor frames, commands and receipts. The branch itself is never a demonstration.
    continuous = base / "continuous" / key
    if source.parent.name == "D":
        continuous = source
    if (continuous / "result.json").exists():
        result = verify(continuous)
        n = (
            next(
                t["decision_id"]
                for t, seq in aligned(source / "public")
                if seq[-1]["receipt"]["status"] == "failed"
            )
            + 1
        )
        require(not read(continuous / "private/runtime.json")["lineage"], "Spliced continuation")
        end_step = list(aligned(source / "public"))[n - 1][0]["end_step"]
        confirmed = (
            result["reset"] == original["reset"]
            and comparison(continuous, result)[:n] == comparison(source, original)[:n]
            and list(aligned(continuous / "public"))[:n] == list(aligned(source / "public"))[:n]
            and failure_prefix(source, end_step) == failure_prefix(continuous, end_step)
        )
        outcome = tracking_evidence(continuous, result)
        details["continuous"] = dict(
            status=result["status"],
            prefix=confirmed,
            steps=result["steps"],
            success=result["success"],
            recovered=bool(confirmed and outcome["recovered"]),
            response_decisions=sorted(outcome["recovered"]) if confirmed else [],
        )
    return dict(case=key, source=source.parent.name, matched=matched, responses=details)


def inspect_branches(root, manifest):
    root = Path(root)
    for row in manifest["records"]:
        if row["role"] not in ("search", "validation"):
            continue
        report = root / "branches" / row["id"] / "comparison.json"
        if not report.exists():
            continue
        ref = read(report)
        require(ref["source"] in ("A", "B0", "B1", "C", "D") and ref["case"] == row["id"], "Invalid parent")
        source = root / row["case"]["env_id"] / row["role"] / ref["source"] / row["id"]
        try:
            yield inspect_failure(source, root)
        except (TypeError, OSError, KeyError, ValueError, IndexError, StopIteration) as exc:
            yield dict(case=row["id"], status="error", reason=str(exc)[:200])
