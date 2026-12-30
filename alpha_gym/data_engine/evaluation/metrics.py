"""Host-only summaries over observed episodes, including partials and blocked starts.

Use report() for missing v1 manifest rows. Rates here never invent attempts for
undiscovered cases. Wall time is summed worker time; concurrent workers overlap.
"""

from __future__ import annotations

import math
import os
from collections import Counter, defaultdict
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

import numpy as np

from ..datasets.verify import partial, quality, verify
from ..failures import recovery_evidence
from ..planning.optimization import wilson
from ..util import read, rows

_GROUP = ("environment", "task", "profile", "role", "phase", "toolset", "producer")
_SIGNALS = ("reset", "step", "projection", "render", "inference", "storage")
_FROZEN = ("collection", "test", "transfer")


def _rate(wins, total):
    return {
        "wins": wins,
        "total": total,
        "rate": wins / total if total else None,
        "ci95": list(wilson(wins, total)) if total else None,
    }


def _latency(values):
    if not len(values):
        return {"count": 0, "p50": None, "p95": None, "sum": None}
    p50, p95 = np.percentile(values, (50, 95))
    return {"count": len(values), "p50": float(p50), "p95": float(p95), "sum": float(np.sum(values))}


def _seconds(value):
    if (
        not isinstance(value, (float, int))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("Invalid timer sample")
    return float(value)


def _size(folder):
    size = 0
    for f in folder.rglob("*"):
        # A concurrent writer may have atomically renamed its last chunk.
        with suppress(FileNotFoundError):
            if not f.is_symlink() and f.is_file():
                size += f.stat().st_size
    return size


def _attempt(folder):
    meta = read(folder / "metadata.json")
    row = meta["row"]
    case = row["case"]
    # Blocked starts and interruptions remain in the denominator even with
    # no declared program or terminal score.
    entry = dict(
        path=str(folder),
        schema=meta["schema"],
        case=row["id"],
        # Only the validated training recipe distinguishes paired resets.
        pair_id=row.get("pair_id"),
        member=row.get("member"),
        arm=meta.get("arm") if row.get("pair_id") else None,
        environment=case["env_id"],
        task=row.get("task_ref") or case["task_id"],
        parent=row["parent_task"],
        scene=row["scene_template"],
        role=row["role"],
        profile=meta["profile"],
        phase=meta["phase"],
        toolset=meta.get("toolset", "legacy"),
        producer=meta.get("producer", "agent"),
        started_ns=meta.get("started_ns"),
        status="partial",
        error_type=None,
        success=False,
        verified=False,
        qualified=False,
        public_only=False,
        frozen=False,
        program=None,
        layout=None,
        reset=None,
        calls=0,
        decisions=None,
        steps=0,
        uncertain_step=None,
        elapsed_s=None,
        bytes=_size(folder),
        cross_edition_checked=False,
        recovery_eligible=False,
        corrective_motion=False,
        recovered=False,
        branch_verified=False,
        recovery_level=None,
    )
    timings: dict[str, list[float]] = {}
    try:
        failure = folder / "failure.json"
        if failure.exists() or not (folder / "result.json").exists():
            prefix = partial(folder)
            entry.update(steps=prefix["confirmed"], uncertain_step=prefix["uncertain_step"])
            if failure.exists():
                record = read(failure)
                status = "busy" if record.get("reason", "").startswith("Busy") else "error"
                entry.update(
                    status="unsupported" if record.get("status") == "unsupported" else status,
                    error_type=record.get("error_type"),
                )
            if prefix["uncertain_step"] is not None or (folder / "private/uncertain.json").exists():
                entry["status"] = "uncertain_step"
            return entry, timings
        outcome = verify(folder)
        audit = read(folder / "audit.json")
        clock = folder / "private/timings.json"
        if clock.exists():
            timings = {key: [_seconds(v) for v in seq] for key, seq in read(clock).items() if key in _SIGNALS}
        seconds = outcome.get("elapsed_s")
        ok = bool(outcome["qualified"] and audit["safe"] and quality(folder))
        success = bool(outcome["success"])
        recovery = recovery_evidence(folder, outcome)
        if meta["phase"] == "branch":
            lineage = read(folder / "private/branch.json")
            if (
                not lineage["verified"]
                or lineage["recovery_level"] not in ("A", "B")
                or read(folder / "private/runtime.json")["lineage"] != lineage
                or outcome["qualified"]
            ):
                raise ValueError("Invalid branch lineage")
            entry.update(branch_verified=True, recovery_level=lineage["recovery_level"])
        status = outcome.get("status", "native_failure")
        if success:
            status = "success" if ok else "unqualified"
        elif status in {"episode_boundary", "success"}:
            status = "native_failure"
        entry.update(
            verified=True,
            status=status,
            success=success,
            qualified=ok,
            recovery_eligible=recovery["opportunity"],
            corrective_motion=recovery["moved"],
            recovered=bool(recovery["recovered"]),
            layout=audit["fingerprint"],
            cross_edition_checked=bool(audit.get("cross_edition_checked")),
            reset=outcome["reset"],
            public_only=bool(outcome.get("public_only")),
            frozen=bool(outcome.get("freeze_digest")) and (folder / "private/frozen.json").is_file(),
            program=outcome["program"],
            steps=outcome["steps"],
            calls=outcome["calls"],
            decisions=outcome.get("decisions"),
            elapsed_s=_seconds(seconds) if seconds is not None else None,
        )
    except Exception as exc:
        # A broken trace is a reportable event, never grounds to drop its case.
        entry.update(
            status="invalid",
            error_type=type(exc).__name__,
            verified=False,
            branch_verified=False,
            recovery_level=None,
        )
        timings = {}
    return entry, timings


def _distinct_layout(identities):
    """One unique case, or exactly the registered A/B interventions.

    Control groups operating on a shared reset do not create extra layouts.
    A repeated member with a different reset is never a valid sibling.
    """
    if len(identities) == 1:
        return True
    if len(identities) != 2:
        return False
    cases, roles, pairs, members, resets = map(set, zip(*identities))
    return bool(
        len(cases) == 2
        and len(roles) == len(pairs) == 1
        and all(pairs)
        and members == {"A", "B"}
        and len(resets) == 2
        and all(resets)
    )


def _classify(records):
    from ..tasks import split_conflicts

    claims = [
        dict(
            id=row["case"],
            parent_task=row["parent"],
            role=row["role"],
            physical_digest=row["reset"],
            fingerprint=row["layout"],
        )
        for row in records
    ]
    leaks = {ident for conflict in split_conflicts(claims) for ident in conflict["ids"]}
    trials = defaultdict(list)
    layouts = defaultdict(set)
    for row in records:
        row.update(first=False, public_solved=False, yield_eligible=False, released_candidate=False)
        if row["layout"]:
            layouts[row["layout"]].add(
                (row["case"], row["role"], row.get("pair_id"), row.get("member"), row["reset"])
            )
        if row["phase"] in _FROZEN and row["producer"] == "agent":
            index = tuple(row[k] for k in (*_GROUP, "case")) + (row.get("arm"),)
            trials[index].append(row)
    for attempts in trials.values():
        starts = [e["started_ns"] for e in attempts]
        ambiguous = len(starts) > 1 and (None in starts or len(set(starts)) < len(starts))
        first = min(attempts, key=lambda x: x["started_ns"] or 0)
        first["first"] = True
        # Old runs without a total ordering cannot claim a first-attempt win.
        first["public_solved"] = bool(
            not ambiguous
            and first["verified"]
            and first["public_only"]
            and first["frozen"]
            and first["success"]
            and first["steps"] > 0
        )
        if first["phase"] != "collection" or first["role"] not in ("pilot", "production"):
            continue
        for entry in attempts:
            entry["yield_eligible"] = True
        first["released_candidate"] = bool(
            first["public_solved"]
            and first["qualified"]
            and first["layout"]
            and first["case"] not in leaks
            and (not first["environment"].startswith("libero") or first["cross_edition_checked"])
            and _distinct_layout(layouts[first["layout"]])
        )


def _summary(entries):
    records = [r for r, _ in entries]
    valid = [r for r in records if r["released_candidate"]]
    timings = [_seconds(r["elapsed_s"]) for r in records if r["elapsed_s"] is not None]
    elapsed = math.fsum(timings) if timings and len(timings) == len(records) else None
    layouts = {r["layout"] for r in records if r["verified"] and r["layout"]}
    counts = dict(
        attempts=len(records),
        steps=sum(r["steps"] for r in records),
        qualified_successes=sum(r["verified"] and r["qualified"] and r["success"] for r in records),
        releasable=len(valid),
        releasable_decisions=sum(r["decisions"] or 0 for r in valid),
        distinct_layouts=len(layouts),
    )
    sizes = sum(r["bytes"] for r in records)
    decisions = [r["decisions"] for r in records if r["decisions"] is not None]
    return {
        **counts,
        "cases": len({r["case"] for r in records}),
        "calls": sum(r["calls"] for r in records),
        "decisions": sum(decisions) if decisions else None,
        "decision_traces": len(decisions),
        "statuses": dict(Counter(r["status"] for r in records)),
        "native_success": _rate(sum(r["verified"] and r["success"] for r in records), len(records)),
        "public_solve_at_1": _rate(
            sum(r["public_solved"] for r in records), sum(r["first"] for r in records)
        ),
        "data_yield": _rate(len(valid), sum(r["yield_eligible"] for r in records)),
        "recovery": _rate(sum(r["recovered"] for r in records), sum(r["recovery_eligible"] for r in records)),
        "corrective_motion": sum(r["corrective_motion"] for r in records),
        "branch_reproduction": _rate(
            sum(r["branch_verified"] for r in records), sum(r["phase"] == "branch" for r in records)
        ),
        "recovery_levels": dict(Counter(r["recovery_level"] for r in records if r["branch_verified"])),
        "seconds": elapsed,
        "bytes": sizes,
        "bytes_per_releasable": sizes / len(valid) if valid else None,
        "latency_s": {
            "episode": _latency(timings),
            **{
                key: _latency([v for _, samples in entries for v in samples.get(key, ())]) for key in _SIGNALS
            },
        },
        "per_worker_hour": {k: v * 3600 / elapsed for k, v in counts.items()} if elapsed else None,
    }


def _teacher_status(root, result):
    """Count a solve only with the complete native confirmation journal."""
    trials = result["trials"]
    if result["attempted"] != len(trials) or not 0 <= len(trials) <= result["k"] <= 3:
        return "invalid"
    if result["status"] != "solved":
        return result["status"] if not result["success"] else "invalid"
    plan = read(root / "plan.json")
    if not trials or not result["success"] or not plan["reset"]["safe"]:
        return "invalid"
    for i, trial in enumerate(trials):
        if trial["reset"] != plan["reset"]["physical_digest"] or trial["success"] != (i == len(trials) - 1):
            return "invalid"
        sub = root / str(i)
        count = 0
        for sent, confirmed in zip(rows(sub / "dispatch.jsonl"), rows(sub / "confirmed.jsonl"), strict=True):
            if sent["step"] != count or confirmed["step"] != count + 1 or not confirmed["state_digest"]:
                return "invalid"
            count += 1
        if not count or count != trial["steps"] or confirmed["success"] != trial["success"]:
            return "invalid"
    return "solved"


def _teachers(roots):
    # These journals record teacher evaluations, not deployment episodes or
    # proofs of independent replay. Physical revalidation belongs to qualify().
    paths: set[Path] = set()
    for root in map(Path, roots):
        if not root.is_dir():
            raise FileNotFoundError(root)
        paths.update(p for p in root.rglob("evaluation.json") if p.parent.name == "teacher")
    grouped = defaultdict(list)
    for file in sorted(paths):
        k = None
        try:
            evaluation = read(file)
            k = evaluation["k"]
            status = _teacher_status(file.parent, evaluation)
        except Exception:
            status = "invalid"
        grouped[k].append(status)
    return [
        dict(k=k, solve_at_k=_rate(statuses.count("solved"), len(statuses)), statuses=dict(Counter(statuses)))
        for k, statuses in grouped.items()
    ]


def _index(entries, output):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(output)
    if path.suffix != ".parquet" or any(path.resolve().is_relative_to(Path(r["path"])) for r, _ in entries):
        raise ValueError("Choose a .parquet destination outside the raw episode directories")
    path.parent.mkdir(parents=True, exist_ok=True)
    items = []
    for entry, timings in entries:
        index = dict(entry)
        for key in _SIGNALS:
            values = _latency(timings.get(key, ()))
            index.update({f"{key}_{k}_s": values[k] for k in ("p50", "p95", "sum")})
        items.append(index)
    table = pa.Table.from_pylist(items) if items else pa.table({"case": pa.array([], type=pa.string())})
    temp = path.with_name(uuid4().hex + ".tmp")
    try:
        pq.write_table(table, temp, compression="zstd")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def measure(paths, output=None, *, teacher_roots=()):
    """Return observed trial metrics. Optionally write a private, per-attempt Parquet index."""
    entries = [_attempt(path) for path in sorted({Path(p).resolve() for p in paths})]
    _classify([record for record, _ in entries])
    groups = defaultdict(list)
    for entry, timings in entries:
        groups[tuple(entry[k] for k in _GROUP)].append((entry, timings))
    if output is not None:
        _index(entries, output)
    return dict(
        schema="alpha_gym.metrics/v2",
        overall=_summary(entries),
        groups=[
            dict(zip(_GROUP, key, strict=True), **_summary(items)) for key, items in sorted(groups.items())
        ],
        teacher=_teachers(teacher_roots),
        index=str(output) if output is not None else None,
    )
