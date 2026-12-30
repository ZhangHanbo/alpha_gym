"""Audit fixed production ranges across long and parent jobs from one frozen installation.

This is a trusted host operation. Run as python -m tools.rua.check_horizon.
The output contains provenance and evaluation evidence, not public model inputs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median

from alpha_gym.data_engine.rua.evidence import verified_report
from alpha_gym.data_engine.rua.horizon import structure
from alpha_gym.data_engine.rua.scaling import _pair, interval
from alpha_gym.data_engine.tasks.restock import REFERENCE as RESTOCK
from alpha_gym.data_engine.tasks.service import REFERENCE as SERVICE
from alpha_gym.data_engine.util import digest, encode, file_hash, read, rows, write

from .review_snapshot import _completed

TRACKS = ("public", "expert")
PROFILES = ("robot_rgbd", "benchmark_rgb")
EXTENSIONS = (SERVICE, RESTOCK)


def _rate(success, total):
    return dict(count=success, total=total, wilson95=interval(success, total))


def _support(events):
    placements = [e for e in events if e["effect"] != "native"]
    if not placements or any(
        type(e["following_steps"]) is not int
        or type(e["supported_steps"]) is not int
        or not 0 <= e["supported_steps"] <= e["following_steps"] <= 10
        for e in placements
    ):
        raise ValueError("Missing support history. Use a collection with measured transitions on both tracks")
    return dict(
        placements=len(placements),
        full_window=sum(e["following_steps"] == 10 for e in placements),
        full_support=sum(e["supported_steps"] == 10 for e in placements),
        no_follow_up=sum(e["following_steps"] == 0 for e in placements),
        interrupted=sum(e["supported_steps"] < e["following_steps"] for e in placements),
        measured_ticks=sum(e["following_steps"] for e in placements),
        supported_ticks=sum(e["supported_steps"] for e in placements),
    )


def _grips(journal):
    """Count closure edges within each teacher transfer, not extra actions in the whole episode."""
    result = {}
    for phase, records in groupby(journal, key=lambda r: r["phase"]):
        if not phase.startswith("carry_"):
            continue
        if phase in result:
            raise ValueError("Repeated non-contiguous carry phase")
        commands = [r["action"][6] > 0 for r in records]
        closes = sum(held for held, _ in groupby(commands))
        if not closes or commands[-1]:
            raise ValueError("No completed grasp cycle for placement")
        result[phase] = dict(ticks=len(commands), closes=closes)
    return result


def _check_long(folder, item, measurement):
    if measurement["expert_evidence"] != "confirmed_transitions":
        raise ValueError("Cannot certify a route without private transition evidence")
    for key in TRACKS:
        track = measurement[key]
        track["support"] = _support(track["events"])
    private = folder / item["expert"] / "private/teacher"
    trials = read(private / "evaluation.json")["trials"]
    phases = _grips(rows(private / str(len(trials) - 1) / "dispatch.jsonl"))
    expert = measurement["expert"]
    if len(phases) != expert["support"]["placements"] or expert["steps"] != item["teacher_training_steps"]:
        raise ValueError("Wrong teacher training stream")
    expert["multiple_closures"] = {k: v for k, v in phases.items() if v["closes"] > 1}
    # Phase logs do not distinguish every internal retry. Exclude the entire affected
    # phase as a conservative sensitivity check, even the ticks that did make progress.
    excluded = sum(v["ticks"] for v in expert["multiple_closures"].values())
    expert["conservative_s"] = max(0, expert["active_s"] - excluded * expert["seconds"] / expert["steps"])


def _trial(folder, item, row, run):
    paired = item["accepted"] and item["teacher_success"]
    fields = (
        "accepted",
        "teacher_success",
        "first_success",
        "teacher_first_success",
        "infrastructure",
        "status",
        "teacher_status",
        "retries",
        "steps",
        "teacher_steps",
        "teacher_training_steps",
        "slot",
        "reset",
        "fingerprint",
        "rollout",
        "expert",
    )
    result = {k: item[k] for k in fields}
    result.update(
        paired=paired,
        seed=row["case"]["seed"],
        scene=row["scene_template"],
        run=run["identity"],
        first_pass=paired and item["first_success"] and item["teacher_first_success"] and not item["retries"],
    )
    if (folder / item["rollout"] / "public/receipts.jsonl").is_file():
        receipts = list(rows(folder / item["rollout"] / "public/receipts.jsonl"))
        if receipts:
            last = receipts[-1]["result"]
            result["final_receipt"] = {k: last.get(k) for k in ("status", "reason", "stage")}
    if paired:
        ref = row["task_ref"]
        metric = _pair(folder, item, extended=ref if ref in EXTENSIONS else None)
        if ref in EXTENSIONS:
            _check_long(folder, item, metric)
        result["measurement"] = metric
    return result


def _cohort(records, indices):
    booked = set(indices)
    if set(records) != booked or any(i != int(v["slot"]) for i, v in records.items()):
        raise ValueError("Incomplete or unexpected production range")
    if any(v.get("missing") for v in records.values()):
        raise ValueError("Incomplete receipts")
    for field in ("seed", "reset", "fingerprint"):
        observed = [v[field] for v in records.values() if v[field] is not None]
        if len(observed) != len(set(observed)):
            raise ValueError(f"Repeated {field} within a production cohort")
    ordered = [records[i] for i in indices]
    results = {
        k: _rate(sum(v[k] for v in ordered), len(indices))
        for k in (
            "first_success",
            "teacher_first_success",
            "accepted",
            "teacher_success",
            "first_pass",
            "paired",
        )
    }
    return dict(
        rates=results,
        infrastructure=sum(v["infrastructure"] for v in ordered),
        public_status=dict(Counter(v["status"] for v in ordered)),
        teacher_status=dict(Counter(v["teacher_status"] for v in ordered)),
        trials=ordered,
    )


def _durations(metric):
    return {k: metric[k]["active_s"] for k in TRACKS}


def _ratios(metric, baseline):
    values = {k: v / baseline[k] for k, v in _durations(metric).items()}
    values["operations"] = metric["operations"] / baseline["operations"]
    return dict(ratios={k: round(v, 5) for k, v in values.items()}, tenfold=min(values.values()) >= 10)


def _compare(short, extended):
    controls = {r["slot"]: r["measurement"] for r in short["trials"] if r["paired"]}
    if not controls:
        return dict(evaluable=False, reason="no_paired_baseline")
    samples = dict(operations=[m["operations"] for m in controls.values()])
    samples.update({k: [m[k]["active_s"] for m in controls.values()] for k in TRACKS})
    medians = {k: median(v) for k, v in samples.items()}
    maximum = {k: max(v) for k, v in samples.items()}
    counts: Counter[str] = Counter()
    support: dict[str, Counter] = {k: Counter() for k in TRACKS}
    for item in extended["trials"]:
        if not item["paired"]:
            continue
        metric = item["measurement"]
        for k in TRACKS:
            support[k].update(metric[k]["support"])
        checks = dict(median=_ratios(metric, medians), slowest=_ratios(metric, maximum))
        if item["slot"] in controls:
            control = controls[item["slot"]]
            checks["same_slot"] = _ratios(metric, dict(_durations(control), operations=control["operations"]))
            counts["same_slot_total"] += 1
        checks["lower_bound"] = _ratios(
            dict(metric, expert=dict(active_s=metric["expert"]["conservative_s"])), medians
        )
        for name, outcome in checks.items():
            counts[name] += outcome["tenfold"]
        counts["qualified"] += checks["median"]["tenfold"] and checks["lower_bound"]["tenfold"]
        item["checks"] = checks
    return dict(
        evaluable=True,
        baseline_medians=medians,
        slowest_baseline=maximum,
        support={k: dict(v) for k, v in support.items()},
        observed_matches={
            k: counts[k] for k in ("median", "slowest", "same_slot", "same_slot_total", "lower_bound")
        },
        qualified=_rate(counts["qualified"], len(extended["trials"])),
    )


def audit(collections, installation, first_slot, count, extensions=EXTENSIONS, profiles=PROFILES):
    if not 0 <= first_slot < first_slot + count <= 100_000_000:
        raise ValueError("Invalid production interval")
    requested = {task for ext in extensions for task in (ext, ext.partition("@")[0])}
    wheel = read(Path(installation) / "deployment.json")["wheel"]
    indices = range(first_slot, first_slot + count)
    inputs = {}
    outcomes: dict[tuple[str, str], dict] = defaultdict(dict)
    for job, path, entry in _completed([Path(p).resolve(strict=True) for p in collections], wheel):
        if job.task not in requested or job.profile not in profiles:
            continue
        if entry["start"] >= indices.stop or entry["start"] + entry["count"] <= first_slot:
            continue
        if path is None:
            raise ValueError(f"Failed worker receipt for {job.key}, first slot {entry['start']}")
        inputs[str(path)] = file_hash(path)
        group = outcomes[job.task, job.profile]
        for run, folder, row, item in verified_report(path, job.task):
            slot = row["ordinal"]
            if slot not in indices:
                continue
            if run["profile"] != job.profile or slot in group:
                raise ValueError("Mismatched profile or duplicate slot")
            group[slot] = _trial(folder, item, row, run)

    results = {}
    for ext in extensions:
        for profile in profiles:
            parent = ext.partition("@")[0]
            short = _cohort(outcomes[parent, profile], indices)
            long = _cohort(outcomes[ext, profile], indices)
            comparison = _compare(short, long)
            results[f"{profile}/{ext}"] = dict(
                task=ext,
                profile=profile,
                plan=structure(ext),
                baseline=short,
                extended=long,
                comparison=comparison,
            )
    agreement = {}
    if len(profiles) > 1:
        for task in sorted(requested):
            a, b = (outcomes[task, p] for p in PROFILES)
            if any((a[i]["seed"], a[i]["scene"]) != (b[i]["seed"], b[i]["scene"]) for i in indices):
                raise ValueError("Observation profiles use different production cases")
            both = [i for i in indices if a[i]["reset"] and b[i]["reset"]]
            if any(a[i]["reset"] != b[i]["reset"] for i in both):
                raise ValueError("Initial state differs between sensor profiles")
            agreement[task] = dict(comparable=len(both), same_reset=len(both))
    return dict(
        schema="alpha_gym.rua.long_review/v1",
        wheel=wheel,
        first_slot=first_slot,
        count=count,
        groups=results,
        reports=inputs,
        cross_profile=agreement,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collections", type=Path, nargs="+")
    parser.add_argument("--installation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-slot", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--extension", choices=EXTENSIONS)
    parser.add_argument("--profile", choices=PROFILES)
    args = parser.parse_args()
    data = audit(
        args.collections,
        args.installation,
        args.first_slot,
        args.count,
        [args.extension] if args.extension else EXTENSIONS,
        [args.profile] if args.profile else PROFILES,
    )
    write(args.output, dict(**data, sha256=digest(data)))
    print(encode({k: v["comparison"].get("qualified") for k, v in data["groups"].items()}))
    if not all(
        v["comparison"].get("qualified", {}).get("count", 0) == args.count
        and not v["baseline"]["infrastructure"]
        and not v["extended"]["infrastructure"]
        for v in data["groups"].values()
    ):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
