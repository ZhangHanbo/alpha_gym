"""Paired throughput diagnostics using worker seconds, never a public evaluation score."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

from ..util import digest, read
from .metrics import _attempt, _seconds
from .report import discover


def _batch(roots, times):
    if times is not None and not isinstance(times, Mapping):
        raise ValueError("Expected case ID to worker seconds mapping")
    timers = {}
    for key, value in (times or {}).items():
        elapsed = _seconds(value)
        if not elapsed or not isinstance(key, str):
            raise ValueError("Expected positive worker seconds per case ID")
        timers[key] = elapsed
    if isinstance(roots, (str, Path)):
        roots = [roots]
    result = {}
    for folder in discover(roots):
        row, _ = _attempt(folder)
        key = row["case"]
        if key in result:
            raise ValueError(f"Duplicate case {key}. Supply one attempt per case per batch")
        row["identity"] = digest(read(folder / "metadata.json")["row"]["case"])
        row["uncertain"] = row["uncertain_step"] is not None or (folder / "private/uncertain.json").exists()
        row["wall_s"] = timers.get(key, row["elapsed_s"]) or None
        row["timer_source"] = "external" if key in timers else ("sealed" if row["wall_s"] else None)
        result[key] = row
    return result


def _exclusion(a, b, expected):
    present = [r for r in (a, b) if r]
    if any(r["role"] not in ("pilot", "search", "validation") for r in present):
        return "protected_split"
    if any(r["uncertain"] for r in present):
        return "uncertain_dispatch"
    if len(present) != 2 or not all(r["verified"] for r in present):
        return "missing_or_unverified"
    if a["phase"] != "diagnostic" or b["phase"] != "diagnostic":
        return "not_diagnostic"
    if (
        a["identity"] != b["identity"]
        or a["role"] != b["role"]
        or a["producer"] != b["producer"]
        or (
            expected is not None
            and (digest(expected["case"]) != a["identity"] or expected["role"] != a["role"])
        )
    ):
        return "different_case_or_producer"
    if not a["wall_s"] or not b["wall_s"]:
        return "untimed"
    if a["profile"] != b["profile"] or not a["reset"] or a["reset"] != b["reset"]:
        return "different_initial_state_or_profile"
    if not a["layout"] or a["layout"] != b["layout"]:
        return "different_layout"
    return None


def _summary(items):
    wall = math.fsum(r["wall_s"] for r in items)
    wins = sum(bool(r["success"] and r["qualified"]) for r in items)
    size = sum(r["bytes"] for r in items)
    return dict(
        attempts=len(items),
        verified_native_wins=wins,
        steps=sum(r["steps"] for r in items),
        worker_seconds=wall,
        wins_per_worker_hour=3600 * wins / wall if wall else None,
        bytes=size,
        bytes_per_win=round(size / wins) if wins else None,
    )


def _pairs(a, b, ids):
    x, y = _summary([a[k] for k in ids]), _summary([b[k] for k in ids])
    rate = x["wins_per_worker_hour"]
    return dict(
        paired=len(ids),
        baseline=x,
        v2=y,
        wins_per_hour_ratio=y["wins_per_worker_hour"] / rate if rate else None,
        size_ratio=y["bytes"] / x["bytes"] if x["bytes"] else None,
        changed_action_lengths=[k for k in ids if a[k]["steps"] != b[k]["steps"]],
        changed_programs=[k for k in ids if a[k]["program"] != b[k]["program"]],
    )


def compare(baseline, candidate, *, baseline_times=None, candidate_times=None, manifest=None):
    """Compare two diagnostic batches by exact case, profile, layout and measured reset.

    Pass a directory or iterable of directories per batch. Optional case ID to
    seconds maps override sealed elapsed_s. Supply a manifest with records to
    include cases missing on both sides. Timers must cover the same operations
    on comparable hardware. Concurrent worker time can exceed elapsed wall time.
    """
    a, b = _batch(baseline, baseline_times), _batch(candidate, candidate_times)
    expected = {}
    if manifest is not None:
        for row in manifest["records"]:
            if row["id"] in expected:
                raise ValueError("Duplicate manifest case")
            expected[row["id"]] = row
        if (a.keys() | b.keys()) - expected.keys():
            raise ValueError("Batch contains cases outside the manifest")
    coverage = []
    paired = []
    for key in sorted(a.keys() | b.keys() | expected.keys()):
        left, right = a.get(key, {}), b.get(key, {})
        environment = expected[key]["case"]["env_id"] if key in expected else (left or right)["environment"]
        reason = _exclusion(left, right, expected.get(key))
        if not reason:
            paired.append(key)
        coverage.append(
            dict(
                case=key,
                environment=environment,
                v1=left.get("status", "missing"),
                v2=right.get("status", "missing"),
                baseline_wall_s=left.get("wall_s"),
                v2_wall_s=right.get("wall_s"),
                baseline_timer_source=left.get("timer_source"),
                v2_timer_source=right.get("timer_source"),
                excluded_reason=reason,
            )
        )
    groups = {
        env: _pairs(a, b, [key for key in paired if a[key]["environment"] == env])
        for env in sorted({c["environment"] for c in coverage})
    }
    return dict(
        schema="alpha_gym.comparison/v2",
        scope="Diagnostic attempts only. Worker seconds may overlap. No release or public score.",
        population=len(coverage),
        paired=_pairs(a, b, paired),
        groups=groups,
        cases=coverage,
        exclusions=dict(Counter(r["excluded_reason"] for r in coverage if r["excluded_reason"])),
    )
