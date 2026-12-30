"""Audit complete paired schedules. Missing and rejected traces remain in the denominator."""

from __future__ import annotations

import multiprocessing as mp
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..datasets.turns import aligned
from ..datasets.verify import public_parameters, quality, require, verify
from ..failures import comparable, comparison, recovery_evidence
from ..planning.backtracking import implementation
from ..planning.conditional import ROUTES
from ..planning.paired import SPLITS, TARGETS, check_lock, public_programs, qualified
from ..tasks.pairs import FAMILIES
from ..util import digest, read, rows, write
from .counterfactuals import inspect_branches
from .decision_replay import replay
from .metrics import _rate, _size


def _teacher(path, row, reset):
    from ..execution.pair_teacher import _files, _verify

    private = path / "private"
    journal = private / "teacher"
    base = path.parents[2]
    k = 3 if row["role"] in SPLITS[:2] else 1
    summary = _verify(journal, row, reset, k)
    expected = dict(
        protocol=digest(read(base / "teacher_protocol.json")),
        case=row["id"],
        bundle=None if k == 3 else digest(read(base / "locks/bundle.json")),
        role=row["role"],
        reset=reset,
        arm="E",
        k=k,
    )
    require(
        read(private / "claim.json") == expected
        and read(private / "seal.json") == dict(claim=expected, files=_files(journal), summary=summary),
        "Unverified teacher evidence",
    )
    require(summary["status"] in ("solved", "no_witness", "failed"), summary["status"])
    return summary


def _trial(path, row, reset, arm, program, lock):
    meta = read(path / "metadata.json")
    result = verify(path)
    public = path / "public"
    require(
        meta["row"] == row
        and meta.get("arm") == arm
        and meta["producer"] == "agent"
        and meta["toolset"] == "skills"
        and result["public_only"]
        and result["qualified"]
        and result["phase"]
        == {"production": "collection", "test_scene": "test"}.get(row["role"], row["role"])
        and result["reset"] == reset
        and result["profile"] == "robot_rgbd"
        and result["program"] == digest(program)
        and result["freeze_digest"] == (digest(lock) if lock else None)
        and (public / "hardware.json").exists()
        and "controller_segments" in result
        and quality(path),
        "Incorrect paired rollout identity or qualification",
    )
    evidence = replay(public, row["case"]["env_id"])
    require((arm == "A") == (evidence is None), "Unexpected decision model")
    parameters = public_parameters(public, row["case"]["env_id"])
    # First commanded grasp descent only. A missing grasp is a recorded coverage gap.
    grasp = next((p for p in parameters if p["phase"] == "descend" and not p["hold"]), None)
    turns = list(aligned(public))
    effects = list(rows(path / "private/effects.jsonl")) if result["steps"] else []
    outcome = effects[-1]["native_metrics"] if effects else {}
    native = bool(outcome.get("native_success"))
    verified = outcome.get("training_task", {})
    passed = (
        native
        and result["success"]
        and all(verified.get(i) for i in ("initialization", "goal", "constraint", "process"))
    )
    coverage: Counter[str] = Counter()
    for seg in rows(public / "controller_segments.jsonl"):
        span = seg["end_step"] - seg["start_step"]
        for channel in {c["controller"] for c in seg["channels"]}:
            coverage[channel] += span
        if seg["channels"]:
            coverage["covered"] += span
        if seg["tool"] == "native_step":
            coverage["native_step"] += span
    recovery = recovery_evidence(path, result)
    failures = [
        item["receipt"].get("reason", item["receipt"]["status"])
        for _, seq in turns
        for item in seq
        if item["receipt"]["status"] != "success" and item["receipt"].get("reason") != "episode_boundary"
    ]
    return dict(
        status=result["status"],
        success=bool(passed),
        native=native,
        grasp_target=grasp["target"] if grasp else None,
        target_units=grasp["units"] if grasp else None,
        grasp_effector=grasp["effector"] if grasp else None,
        verified=verified,
        decisions=len(turns),
        segments=result["controller_segments"],
        steps=result["steps"],
        start=meta["started_ns"] / 1e9,
        seconds=result["elapsed_s"],
        bytes=_size(path),
        coverage=dict(coverage),
        opportunity=recovery["opportunity"],
        recovered=bool(recovery["recovered"] and passed),
        failure=failures[-1] if failures else None,
        **(evidence or {}),
    )


def _slots(base, cases, arm, resets, program, lock, error):
    for row in cases:
        location = base / row["role"] / arm / row["id"]
        entry = dict(
            case=row["id"],
            pair=row["pair_id"],
            member=row["member"],
            success=False,
            status="missing",
            arm=arm,
            role=row["role"],
            environment=row["case"]["env_id"],
        )
        if location.exists():
            try:
                if error:
                    raise ValueError(error)
                if (location / "failure.json").exists():
                    raise ValueError(read(location / "failure.json")["reason"])
                if arm == "E":
                    if (location / "private/seal.json").exists():
                        entry.update(_teacher(location, row, resets[row["id"]]))
                elif (location / "result.json").exists():
                    entry.update(_trial(location, row, resets[row["id"]], arm, program, lock))
            except (KeyError, TypeError, ValueError, IndexError, RuntimeError, OSError, StopIteration) as exc:
                entry.update(status="error", reason=f"{type(exc).__name__}: {exc}"[:300])
        yield entry


def pair_passed(pair, effect):
    """The first semantic action is scored, never the number of observations or a skill subcall."""
    return set(pair) == {"A", "B"} and all(
        pair[m]["success"]
        and pair[m].get("evidence")
        and pair[m].get("observed") == pair[m].get("route") == route
        for m, route in zip("AB", ROUTES[effect], strict=True)
    )


def _adaptation(entries):
    """Compare consecutive independent layouts within each intervention and effector.

    This is control adaptation, not an additional agent decision. A missing target
    cannot improve the rate. Report the eligible subset separately.
    """
    valid = changed = scheduled = 0
    for member in "AB":
        members = [e for e in entries if e["member"] == member]
        for a, b in zip(members, members[1:]):
            scheduled += 1
            if (
                not a.get("grasp_target")
                or not b.get("grasp_target")
                or a["grasp_effector"] != b["grasp_effector"]
                or a["target_units"] != b["target_units"]
            ):
                continue
            valid += 1
            delta = np.subtract(a["grasp_target"], b["grasp_target"])
            changed += int(np.max(np.abs(delta)) > (0.01 if a["target_units"] == "m" else 0.05))
    return dict(
        changed=changed,
        comparable=valid,
        scheduled=scheduled,
        rate=changed / scheduled if scheduled else None,
    )


def _summary(entries, effect):
    pairs: dict[str, dict] = defaultdict(dict)
    by_controller: Counter[str] = Counter()
    for r in entries:
        pairs[r["pair"]][r["member"]] = r
        by_controller.update(r.get("coverage", {}))
    passed = sum(bool(pair_passed(pair, effect)) for pair in pairs.values())
    wins = sum(r["success"] for r in entries)
    total = len(entries)
    errors = sum(r["status"] == "error" for r in entries)
    missing = sum(r["status"] == "missing" for r in entries)
    elapsed = sum(r.get("seconds", 0) for r in entries)
    effective = sum(r.get("decisions", 0) for r in entries if r["success"])
    opportunities = sum(r.get("opportunity", False) for r in entries)
    steps = sum(r.get("steps", 0) for r in entries)
    points = [r["reference_m"] for r in entries if r.get("reference_m") is not None]
    return dict(
        environment=entries[0]["environment"],
        arm=entries[0]["arm"],
        role=entries[0]["role"],
        attempts=total,
        completed=total - errors - missing,
        errors=errors,
        missing=missing,
        wins=wins,
        native=None if entries[0]["arm"] == "E" else sum(t.get("native", False) for t in entries),
        pairs=len(pairs),
        passed=passed,
        pds=_rate(passed, len(pairs)),
        worst_member_rate=min(sum(r["success"] for r in entries if r["member"] == m) for m in "AB")
        / len(pairs),
        steps=steps,
        controller_steps=dict(by_controller),
        adaptation=_adaptation(entries),
        coverage=by_controller["covered"] / steps if steps and entries[0]["arm"] != "E" else None,
        native_step_rate=by_controller["native_step"] / steps if steps and entries[0]["arm"] != "E" else None,
        decisions=sum(r.get("decisions", 0) for r in entries),
        effective_decisions=effective,
        segments=sum(r.get("segments", 0) for r in entries),
        bytes=sum(r.get("bytes", 0) for r in entries),
        worker_hours=elapsed / 3600,
        pairs_per_worker_hour=passed * 3600 / elapsed if elapsed else None,
        effective_decisions_per_worker_hour=effective * 3600 / elapsed if elapsed else None,
        route_counts=dict(Counter(r["route"] for r in entries if r.get("route"))),
        distinct_reference_cm=len({tuple(np.rint(np.asarray(p) * 100)) for p in points}),
        failures=dict(Counter(r["failure"] for r in entries if r.get("failure") and not r["success"])),
        recovery=_rate(sum(r.get("recovered", False) for r in entries), opportunities),
    )


def _contrasts(records):
    # Resample whole pairs, keeping both interventions and all arms together, stratified by family.
    out = []
    for role in SPLITS[2:]:
        for treatment, baseline in (("C", "B"), ("C", "A"), ("D", "C")):
            groups: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
            missing = 0
            for r in records:
                if r["role"] == role and r["arm"] in {treatment, baseline}:
                    groups[r["environment"]][r["pair"]] += (0.5 if r["arm"] == treatment else -0.5) * r[
                        "success"
                    ]
                    missing += int(r["status"] in ("error", "missing"))
            rng = np.random.default_rng(210)
            samples = np.mean(
                [rng.choice(list(g.values()), size=(10000, len(g))).mean(axis=1) for g in groups.values()],
                axis=0,
            )
            out.append(
                dict(
                    role=role,
                    contrast=treatment + "-" + baseline,
                    incomplete=missing,
                    delta=float(np.mean([np.mean(list(g.values())) for g in groups.values()])),
                    ci95=None if missing else np.quantile(samples, [0.025, 0.975]).tolist(),
                )
            )
    return out


def _swaps(root, records):
    by_case: dict[str, dict] = defaultdict(dict)
    for r in records:
        if r["role"] in SPLITS[:2] and r["arm"] in {"B0", "B1"} and r["status"] not in ("error", "missing"):
            by_case[r["case"]][r["arm"]] = r
    for key, data in by_case.items():
        if len(data) != 2:
            continue
        a, b = data["B0"], data["B1"]
        prefix = []
        for r in (a, b):
            path = root / r["environment"] / r["role"] / r["arm"] / key
            prefix.append(comparison(path, read(path / "result.json")))
        matched = comparable(*prefix)
        verdict = None
        if matched:
            if a["success"] != b["success"]:
                verdict = "B0" if a["success"] else "B1"
            elif a["success"]:
                verdict = "tie" if a["steps"] == b["steps"] else min(data, key=lambda arm: data[arm]["steps"])
        yield dict(
            case=key,
            environment=a["environment"],
            pair=a["pair"],
            member=a["member"],
            matched=matched,
            preferred=verdict,
            steps=[a["steps"], b["steps"]],
            wins=[a["success"], b["success"]],
        )


def _sensitivity(swaps, records):
    """One registered routing opportunity per C episode, tested only on development.

    An exclusive win is evidence of a consequential choice between these particular
    implementations. Distinct costs with the same binary outcome are kept separate.
    """
    routing = {s["case"]: s for s in swaps if s["matched"]}
    counts: Counter[str] = Counter()
    winners: dict[str, list[int]] = defaultdict(list)
    pairs = set()
    for row in records:
        if row["role"] not in SPLITS[:2] or row["arm"] != "C":
            continue
        pairs.add(row["pair"])
        counts["scheduled"] += 1
        counts["decisions"] += row.get("decisions", 0)
        swap = routing.get(row["case"])
        if not swap:
            continue
        counts["matched"] += 1
        a, b = swap["wins"]
        if a == b:
            counts["both" if a else "neither"] += 1
            continue
        counts["both_moved" if min(swap["steps"]) > 0 else "no_motion"] += 1
        winner = int(b)
        counts[f"B{winner}_only"] += 1
        winners[row["pair"]].append(winner)
        effect = "placed" if row["environment"] == "dual_franka" else "inside"
        if row.get("route") == ROUTES[effect][winner] and row.get("evidence") and row["success"]:
            counts["verified_choices"] += 1
    decisive = counts["B0_only"] + counts["B1_only"]
    opposite = sum(set(values) == {0, 1} for values in winners.values())
    return dict(
        scheduled=counts["scheduled"],
        matched=counts["matched"],
        decisive=decisive,
        decisive_both_moved=counts["both_moved"],
        decisive_refusal_or_uncertainty=counts["no_motion"],
        B0_only=counts["B0_only"],
        B1_only=counts["B1_only"],
        both=counts["both"],
        neither=counts["neither"],
        opposite_winners=_rate(opposite, len(pairs)),
        verified_choices=counts["verified_choices"],
        decisions=counts["decisions"],
    )


def _batch(job):
    args, effect = job
    entries = list(_slots(*args))
    return _summary(entries, effect), entries


def audit_decisions(dataset, *, qualification=None, output=None, workers=1):
    root = Path(dataset)
    manifest = read(root / "manifest.json")
    q = read(qualification or root / "qualification/qualification.json")
    resets = qualified(manifest, q)
    if workers < 1:
        raise ValueError("Use at least one audit worker")
    jobs = []
    groups = []
    records = []
    for family, effect in zip(FAMILIES, ("placed", "inside"), strict=True):
        env = family.split("/")[0]
        base = root / env
        options = public_programs(env, "robot_rgbd", effect)
        schedule = read(base / "schedule.json") if (base / "schedule.json").exists() else None
        if schedule:
            require(
                schedule["manifest"] == manifest["sha256"]
                and schedule["qualification"] == q["sha256"]
                and schedule["code"] == implementation(family + "@paired")
                and schedule["targets"] == TARGETS
                and schedule["task"] == family + "@paired",
                "Schedule changed",
            )
        if schedule and (base / "locks/bundle.json").exists():
            from ..execution.pair_teacher import _bundle

            _bundle(base, manifest, schedule, resets, read(base / "discovery.json"))
        for role in SPLITS:
            cases = [r for r in manifest["records"] if r["case"]["env_id"] == env and r["role"] == role]
            for arm in [*options, "E"] if role in SPLITS[:2] else "ABCDE":
                lock = None
                program = options.get(arm)
                error = None if schedule else "Missing schedule"
                if role in SPLITS[2:] and arm != "E" and (base / role / arm).exists():
                    try:
                        lock = read(base / "locks" / (arm + ".json"))
                        check_lock(lock, manifest, family + "@paired", "robot_rgbd", arm)
                        require(
                            read(base / "locks/bundle.json")[arm] == lock["digest"],
                            "Lock differs from bundle",
                        )
                        program = lock["program"]
                    except (KeyError, TypeError, ValueError, OSError) as exc:
                        error = str(exc)
                jobs.append(((base, cases, arm, resets, program, lock, error), effect))
    if workers == 1:
        batches = list(map(_batch, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            batches = list(pool.map(_batch, jobs))
    for group, entries in batches:
        groups.append(group)
        records.extend(entries)
    swaps = list(_swaps(root, records))
    coverage = dict(
        scheduled=len(records),
        errors=sum(t["errors"] for t in groups),
        missing=sum(t["missing"] for t in groups),
        completed=sum(t["completed"] for t in groups),
    )
    report = dict(
        schema="alpha_gym.paired.audit/v1",
        manifest=manifest["sha256"],
        targets=TARGETS,
        groups=groups,
        coverage=coverage,
        contrasts=_contrasts(records),
        trials=records,
        counterfactuals=swaps,
        sensitivity=_sensitivity(swaps, records),
        sensitivity_by_environment={
            env: _sensitivity(swaps, [r for r in records if r["environment"] == env])
            for env in sorted({r["environment"] for r in records})
        },
        recovery_trials=list(inspect_branches(root, manifest)),
    )
    if output:
        write(Path(output), report)
    return report
