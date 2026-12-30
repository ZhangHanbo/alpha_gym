"""Audit matched decisions and physical execution without treating seeds as independent scenes."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np

from ..cases.route_cohort import ARMS, CONDITIONS, DEV, SEEDS
from ..harness.adapters.franka_route import ROUTES
from ..recording import sha
from ..util import digest, rows, write
from .route_acquisition import image, pinned
from .route_execution import POLICIES, validate_results
from .route_study import load_choices


def assess(row, reset, decision):
    tool = decision["tool"]
    if tool == "abstain":
        return dict(correct=False, route_hit=False, target_hit=False, selected=None, tool=tool)
    point = np.asarray(decision["source"]["xy"], dtype=float)
    if tool not in ROUTES or point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError("Invalid predicted route or source")
    matched = np.flatnonzero(np.linalg.norm(np.asarray(reset["xy"]) - point, axis=1) <= 0.01)
    selected = int(matched[0]) if len(matched) == 1 else None
    route = tool == row["route"]
    target = selected == row["target"]
    return dict(correct=route and target, route_hit=route, target_hit=target, selected=selected, tool=tool)


def paired(records):
    group: dict[int, dict] = {}
    for item in records:
        cells = group.setdefault(item["parent"], {})
        if item["condition"] in cells:
            raise ValueError("Duplicate counterfactual")
        cells[item["condition"]] = item
    if not group or any(set(c) != set(CONDITIONS) for c in group.values()):
        raise ValueError("Incomplete counterfactual group")
    pairs = list(group.values())
    return dict(
        n=len(records),
        parents=len(pairs),
        hits=sum(r["correct"] for r in records),
        route_hits=sum(r["route_hit"] for r in records),
        target_hits=sum(r["target_hit"] for r in records),
        both=sum(c["base"]["correct"] and c["swap"]["correct"] for c in pairs),
        sham_stable=sum(
            c["base"]["selected"] is not None
            and c["base"]["selected"] == c["sham"]["selected"]
            and c["base"]["tool"] == c["sham"]["tool"]
            for c in pairs
        ),
        choices=dict(Counter(r["tool"] for r in records)),
        by_side={tool: sum(r["correct"] for r in records if r["route"] == tool) for tool in ROUTES},
    )


def _decisions(plan, audits, labels, choices):
    schedule = plan["schedule"]
    cases = {r["key"]: r for r in schedule}
    states = {r["key"]: r for r in audits}

    def entry(key, decision):
        row = cases[key]
        return dict(**row, **assess(row, states[key], decision))

    train = [r for r in schedule if r["split"] == "train"]
    training = paired([entry(r["key"], d) for r, d in zip(train, labels, strict=True)])
    scores = {}
    by_case = {}
    for arm in POLICIES:
        seeds = SEEDS if arm in ARMS else (None,)
        per_seed = []
        for seed in seeds:
            selected = [c for c in choices if c["arm"] == arm and c["seed"] == seed]
            records = [entry(c["key"], c["decision"]) for c in selected]
            for r, c in zip(records, selected, strict=True):
                by_case[r["key"], arm, seed] = dict(**r, decision=digest(c["decision"]))
            per_seed.append(
                dict(
                    seed=seed,
                    total=paired(records),
                    by_family={f: paired([r for r in records if r["family"] == f]) for f in DEV},
                )
            )
        rates = {
            f: fmean(s["by_family"][f]["both"] / s["by_family"][f]["parents"] for s in per_seed) for f in DEV
        }
        scores[arm] = dict(per_seed=per_seed, pair_rate=fmean(rates.values()), pair_by_family=rates)
    return training, scores, by_case


def _check_trace(folder, trial):
    path = folder / f"{trial['key']}-{trial['arm']}.jsonl"
    if trial["status"] == "error":
        return
    events = iter(rows(path))
    last = None
    unsafe = False
    for i in range(trial["steps"]):
        request = next(events, None)
        last = next(events, None)
        if not request or not last or request["step"] != i or last["step"] != i + 1:
            raise ValueError("Missing command or sensor transition")
        command = np.asarray(request["command"], dtype=float)
        if command.shape != (18,) or not np.isfinite(command).all():
            raise ValueError("Invalid native action")
        if any(
            type(last[k]) is not bool for k in ("terminated", "truncated", "success", "ordered", "safety")
        ):
            raise ValueError("Invalid native flags")
        unsafe |= last["safety"]
        if (last["terminated"] or last["truncated"] or unsafe) and i + 1 != trial["steps"]:
            raise ValueError("Commands after a native boundary")
    if next(events, None) is not None:
        raise ValueError("Extra commands beyond reported length")
    success = bool(last and last["terminated"] and last["success"] and last["ordered"] and not unsafe)
    if trial["safety"] is not unsafe or trial["success"] is not success or trial["status"] != "observed":
        raise ValueError("Contradictory execution verdict")
    if last is not None and any(
        last[k] != trial["native_success" if k == "success" else k]
        for k in ("success", "terminated", "truncated", "ordered", "failure")
    ):
        raise ValueError("Final state differs from journal")


def dynamics(results, by_case):
    summary = {}
    for arm in POLICIES:
        subset = [r for r in results if r["arm"] == arm]
        seed = SEEDS[0] if arm in ARMS else None
        successful = 0
        failures: Counter = Counter()
        after_correct: Counter = Counter()
        family: Counter = Counter()
        correct = 0
        errors = 0
        for r in subset:
            case = by_case[r["key"], arm, seed]
            if r["status"] == "error":
                errors += 1
                continue
            if r["decision"] != case["decision"]:
                raise ValueError("Decision substitution")
            correct += int(case["correct"])
            if r["success"]:
                successful += 1
                family[case["family"]] += 1
            else:
                reason = r["failure"] or r["reason"] or r["controller"]
                failures[reason] += 1
                if case["correct"]:
                    after_correct[reason] += 1
        summary[arm] = dict(
            n=len(subset),
            completed=successful,
            errors=errors,
            possible_rate=[successful / len(subset), (successful + errors) / len(subset)],
            by_family={f: family[f] for f in DEV},
            observed_correct=correct,
            failures=dict(failures),
            failed_after_correct=dict(after_correct),
            safety_events=sum(bool(r.get("safety")) for r in subset),
            steps=sum(r.get("steps", 0) for r in subset),
        )
    return summary


def report(root, pin):
    repeat = pinned(root / "replay/results.json", pin)
    main = pinned(root / "execution/results.json", repeat["replay_of"])
    if (
        repeat["predictions"] != main["predictions"]
        or main["code"] != repeat["code"]
        or main["code"] != sha(Path(__file__).with_name("route_execution.py"))
    ):
        raise ValueError("Execution identity drift")
    plan, audits, frozen, labels, choices = load_choices(root, main["predictions"])
    for i, (row, audit) in enumerate(zip(plan["schedule"], audits, strict=True)):
        image(root / "acquisition" / row["split"] / f"{i:03d}.npy", audit["rgb"])
    for name, data in (("execution", main), ("replay", repeat)):
        validate_results(plan["schedule"], data["results"], root / name, name == "replay")
        for trial in data["results"]:
            _check_trace(root / name, trial)
    matches = [r["status"] == "observed" and r == old for r, old in zip(repeat["results"], main["results"])]
    if matches != repeat["matched"]:
        raise ValueError("Incorrect replay verdicts")
    training, scores, by_case = _decisions(plan, audits, labels, choices)
    physical = dynamics(main["results"], by_case)
    result = dict(
        schema="alpha_gym.franka.route-report/v1",
        scope="development_only",
        replay_digest=pin,
        assignment=digest(plan),
        proposed=plan["geometry"],
        training=training,
        per_model=frozen["models"][0]["cost"],
        decisions=scores,
        execution=physical,
        repeat=matches,
        provisional=not all(matches) or any(x["errors"] for x in physical.values()),
    )
    target = root / "report.json"
    if target.exists():
        raise FileExistsError(target)
    write(target, result)
    return digest(result)
