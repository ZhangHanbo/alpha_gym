"""Replay coordinator decisions against job assignments, including failures and early stops."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ..util import digest, read
from .campaign import SCHEMA, Job


@dataclass(frozen=True)
class Review:
    reports: tuple[Path, ...]
    failed: tuple[str, ...]
    shortfalls: dict[str, int]
    attempts: int
    pairs: int
    omitted: int
    not_dispatched: int


def _assignment(root, job, batch, entry):
    """Verify batch identity, ignoring only throughput and other runtime measurements."""
    start = job.start(batch)
    assignment = dict(task=job.task, profile=job.profile, batch=batch, start=start, count=job.batch_size)
    receipt = root / "batches" / f"{batch:08d}" / f"{job.key}.json"
    if not receipt.is_relative_to(root) or receipt.resolve() != receipt or not receipt.is_file():
        raise ValueError("Missing original campaign receipt")
    current = read(receipt)
    for record in (entry, current):
        if digest({k: record.get(k) for k in assignment}) != digest(assignment):
            raise ValueError("Campaign assignment changed")
    if type(entry.get("code")) is not int or entry["code"] != current["code"]:
        raise ValueError("Campaign status changed. Use the latest coordinator report")
    pairs = entry.get("metrics", {}).get("paired_success", 0)
    if (
        type(pairs) is not int
        or not 0 <= pairs <= job.batch_size
        or current.get("metrics", {}).get("paired_success", 0) != pairs
    ):
        raise ValueError("Invalid campaign success count")
    if entry["code"] not in (0, 4):
        return None, pairs
    name = f"{start:09d}-{start + job.batch_size - 1:09d}-1.json"
    expected = root / "jobs" / job.key / "reports" / name
    if (
        current.get("report") != entry.get("report")
        or entry.get("report") != str(expected)
        or expected.resolve() != expected
    ):
        raise ValueError("Campaign batch now identifies a different run")
    report = read(expected)
    items = report["items"]
    if (
        report["task"] != job.task
        or report["profile"] != job.profile
        or len(items) != job.batch_size
        or report["metrics"]["total"] != job.batch_size
        or report["metrics"]["paired_success"] != pairs
        or sum(bool(t["accepted"] and t["teacher_success"]) for t in items) != pairs
        or any(t["infrastructure"] for t in items)
        or (entry["code"] == 0) != bool(pairs)
    ):
        raise ValueError("Campaign outcome differs from the job report")
    return expected, pairs


def review(path):
    """Account for every planned job. Call verified_report on every returned path before use."""
    path = Path(path).resolve(strict=True)
    doc = read(path)
    root = path.parent.parent
    installation = read(root / "campaign.json")
    spec = installation["spec"]
    match = re.fullmatch(r"(\d{8,})-(\d{8,})(?:-min([1-9]\d*))?\.json", path.name)
    if (
        not match
        or path.parent.name != "reports"
        or spec["schema"] != SCHEMA
        or digest(spec) != installation["sha256"]
        or doc["identity"] != installation["sha256"]
    ):
        raise ValueError("Unmatched campaign")
    jobs = [Job(**row) for row in spec["jobs"]]
    counts = {j.key: 0 for j in jobs}
    first, last = map(int, match.groups()[:2])
    goal = int(match[3]) if match[3] else None
    batches = last - first + 1
    if (
        not jobs
        or len(counts) != len(jobs)
        or not 1 <= batches <= 100000
        or doc["expected_jobs"] != batches * len(jobs)
        or doc.get("min_pairs_per_job") != goal
        or goal is not None
        and any(goal > batches * j.batch_size for j in jobs)
    ):
        raise ValueError("Invalid campaign range or target")
    failed: set[str] = set()
    entries = iter(doc["jobs"])
    sources = []
    attempts = accepted = omitted = requested = 0
    for batch in range(first, last + 1):
        dispatched = False
        for job in jobs:
            if job.key in failed or (goal is not None and counts[job.key] >= goal):
                continue
            entry = next(entries, None)
            if not entry:
                raise ValueError("Missing campaign batch")
            dispatched = True
            requested += job.batch_size
            report, paired = _assignment(root, job, batch, entry)
            counts[job.key] += paired
            if report is None:
                failed.add(job.key)
                omitted += job.batch_size
            else:
                sources.append(report)
                attempts += job.batch_size
                accepted += paired
        if not dispatched:
            break
    shortfalls = {key: goal - n for key, n in counts.items() if goal is not None and n < goal}
    # Early coordinator versions did not expose target counts or shortfalls.
    if (
        len(doc["jobs"]) != len(sources) + len(failed)
        or doc["failed"] != sorted(failed)
        or doc["paired"] != sum(counts.values())
        or doc.get("paired_by_job", counts) != counts
        or doc.get("shortfalls", shortfalls) != shortfalls
    ):
        raise ValueError("Campaign accounting changed")
    unused = batches * sum(j.batch_size for j in jobs) - requested
    return Review(tuple(sources), tuple(sorted(failed)), shortfalls, attempts, accepted, omitted, unused)
