"""Outcome-blind E1 schedule and equal-parent analysis of adjudicated learner trials."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import product
from math import ceil
from statistics import fmean

from ..cases import ROLES, example
from ..util import digest

ARMS = ("native", "tool", "duration")
PINS = {"release", "split_inventory", "training", "tool_registry", "worker", "evaluator"}
OBSERVED = {"success", "failure"}
CENSORED = {"aborted", "error", "missing"}


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _validate_ids(values, limit, label):
    if (
        not isinstance(values, list)
        or not values
        or any(type(v) is not int or not 0 <= v < limit for v in values)
        or sorted(set(values)) != values
    ):
        raise ValueError(f"Invalid or unordered {label}")


def schedule(protocol):
    """Freeze all identities in a private artifact before unblinding any learner outcomes."""
    if not isinstance(protocol, dict) or set(protocol) != {"tasks", "seeds", "pins", "policies", "resets"}:
        raise ValueError("Incomplete E1 protocol")
    tasks, seeds = protocol["tasks"], protocol["seeds"]
    _validate_ids(tasks, 7, "RGB tasks")
    _validate_ids(seeds, 2**32, "training seeds")
    if len(seeds) != 5:
        raise ValueError("Require five paired training seeds")
    pins = protocol["pins"]
    if not isinstance(pins, dict) or set(pins) != PINS or not all(map(_sha, pins.values())):
        raise ValueError("Invalid E1 provenance")
    policies = protocol["policies"]
    if not isinstance(policies, dict) or set(policies) != set(ARMS):
        raise ValueError("Invalid policy arms")
    if any(
        not isinstance(p, dict) or set(p) != set(map(str, seeds)) or not all(map(_sha, p.values()))
        for p in policies.values()
    ) or len({h for p in policies.values() for h in p.values()}) != len(ARMS) * len(seeds):
        raise ValueError("Require distinct policy bundle identities for all training runs")
    cases = [example(i, j) for i in tasks for j in ROLES["research_test"]]
    resets = protocol["resets"]
    if (
        not isinstance(resets, dict)
        or set(resets) != {r["id"] for r in cases}
        or not all(map(_sha, resets.values()))
        or len(set(resets.values())) != len(cases)
    ):
        raise ValueError("Require one distinct physical reset for every research case")
    slots = [
        dict(case=row["id"], arm=arm, seed=seed, policy=policies[arm][str(seed)], reset=resets[row["id"]])
        for row, seed, arm in product(cases, seeds, ARMS)
    ]
    payload = dict(
        schema="alpha_gym.e1.plan/v1",
        role="research_test",
        profile="benchmark_rgb",
        protocol=deepcopy(protocol),
        cases=cases,
        slots=slots,
    )
    return dict(payload, digest=digest(payload))


def _key(item):
    return item["case"], item["seed"], item["arm"]


def _adjudications(plan, outcomes):
    scheduled = {_key(slot): slot for slot in plan["slots"]}
    evidence = set()
    observed = {}
    for record in outcomes:
        if (
            not isinstance(record, dict)
            or set(record) != {"case", "seed", "arm", "policy", "reset", "plan", "status", "evidence"}
            or type(record["seed"]) is not int
            or not all(isinstance(record[k], str) for k in record if k != "seed")
            or record["plan"] != plan["digest"]
            or record["status"] not in OBSERVED | {"aborted", "error"}
            or not _sha(record["evidence"])
        ):
            raise ValueError("Invalid E1 adjudication")
        key = _key(record)
        if key not in scheduled or any(record[k] != v for k, v in scheduled[key].items()):
            raise ValueError("Unscheduled trial or policy/reset mismatch")
        if key in observed or record["evidence"] in evidence:
            raise ValueError("Duplicate attempt or reused evidence")
        evidence.add(record["evidence"])
        observed[key] = record
    return observed


def _rates(statuses):
    counts = Counter(statuses)
    n = len(statuses)
    successes = counts["success"]
    unknown = sum(counts[s] for s in CENSORED)
    return dict(
        scheduled=n,
        counts=dict(counts),
        documented=successes / n,
        observed_only=successes / (n - unknown) if n > unknown else None,
        upper=(successes + unknown) / n,
    )


def _summarize(groups):
    parents = {p: {a: _rates(v) for a, v in arms.items()} for p, arms in groups.items()}
    rates: dict[str, dict] = {}
    for a in ARMS:
        summaries = [v[a] for v in parents.values()]
        totals = sum((Counter(s["counts"]) for s in summaries), Counter())
        observed = [s["observed_only"] for s in summaries]
        rates[a] = dict(
            scheduled=sum(totals.values()),
            counts=dict(totals),
            documented=fmean(s["documented"] for s in summaries),
            observed_only=None if None in observed else fmean(observed),
            upper=fmean(s["upper"] for s in summaries),
        )
    effects = {}
    tool = rates["tool"]
    for name in ("native", "duration"):
        control = rates[name]
        effects[f"tool_minus_{name}"] = dict(
            difference=tool["documented"] - control["documented"],
            bounds=[tool["documented"] - control["upper"], tool["upper"] - control["documented"]],
        )
    return dict(arms=rates, effects=effects)


def _sensitivity(parents):
    values = {p: v["effects"]["tool_minus_native"]["difference"] for p, v in parents.items()}
    if len(values) < 2:
        return dict(leave_one_out=None, exploratory_parent_percentiles=None)
    loo = {p: fmean(x for q, x in values.items() if q != p) for p in values}
    if any(
        CENSORED.intersection(parent["arms"][arm]["counts"])
        for parent in parents.values()
        for arm in ("tool", "native")
    ):
        return dict(leave_one_out=loo, exploratory_parent_percentiles=None)
    # E1 has at most five parents. Enumerate the empirical bootstrap exactly (5**5 draws).
    if len(values) > 5:
        raise ValueError("E1 parent population changed")
    distribution = sorted(map(fmean, product(values.values(), repeat=len(values))))
    interval = [distribution[ceil(q * len(distribution)) - 1] for q in (0.025, 0.975)]
    return dict(leave_one_out=loo, exploratory_parent_percentiles=interval)


def analyze(plan, outcomes, *, expected_digest):
    """Reject off-plan observations and keep every scheduled slot, including absent rows."""
    if not isinstance(plan, dict) or not _sha(expected_digest) or plan.get("digest") != expected_digest:
        raise ValueError("Unpinned E1 plan")
    canonical = schedule(plan.get("protocol"))
    if digest(plan) != digest(canonical):
        raise ValueError("Changed E1 schedule or case definitions")
    records = _adjudications(plan, outcomes)
    parents = {r["id"]: r["parent_task"] for r in plan["cases"]}
    all_groups: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    seeds: dict[str, dict[str, dict[str, list[str]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    ledger = []
    for slot in plan["slots"]:
        row = records.get(_key(slot))
        status = row["status"] if row else "missing"
        ledger.append(dict(slot, status=status, evidence=row["evidence"] if row else None))
        p, a = parents[slot["case"]], slot["arm"]
        all_groups[p][a].append(status)
        seeds[str(slot["seed"])][p][a].append(status)
    by_parent = {p: _summarize({p: g}) for p, g in all_groups.items()}
    n_observed = sum(row["status"] in OBSERVED for row in ledger)
    return dict(
        schema="alpha_gym.e1.pilot/v1",
        plan=expected_digest,
        scheduled=len(ledger),
        observed=n_observed,
        complete=n_observed == len(ledger),
        ledger=ledger,
        by_parent=by_parent,
        by_seed={s: _summarize(g) for s, g in seeds.items()},
        **_summarize(all_groups),
        **_sensitivity(by_parent),
    )


def linked_schedule(protocol, cohort, release):
    """Bind the study population to the actual learner files and pre-outcome reset ledger."""
    from ..datasets.bundle import verify_bundle
    from ..datasets.cohort import checked

    plan = schedule(protocol)
    pins = protocol["pins"]
    checked(cohort, pins["split_inventory"])
    manifest = verify_bundle(release, expected_digest=pins["release"])
    if (
        manifest["cohort_digest"] != cohort["digest"]
        or manifest["profile"] != plan["profile"]
        or manifest["scope"] != "geometry_screen_passed"
        or manifest["scope"] != cohort["scope"]
        or cohort["tasks"] != protocol["tasks"]
        or any(cohort["inventory"][key]["reset"] != reset for key, reset in protocol["resets"].items())
    ):
        raise ValueError("E1 requires matching tasks, held-out resets and a geometry-screened release")
    support = manifest["support"]
    if support["instruction_lookup_hits"] == support["decisions"]:
        raise ValueError("Decision targets are fully determined by the training instructions")
    if support["instruction_position_hits"] == support["decisions"]:
        raise ValueError("Decision targets are fully determined by instruction and decision position")
    return plan


def _unique_fields(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("Duplicate field in E1 adjudication")
    return record


def score_study(plan, cohort, release, outcomes, *, expected_digest, adjudications_digest):
    """Recheck study eligibility and score exactly the bytes archived by the evaluator."""
    import hashlib
    import json
    from pathlib import Path

    if not isinstance(plan, dict) or not _sha(expected_digest) or plan.get("digest") != expected_digest:
        raise ValueError("Unpinned E1 plan")
    linked = linked_schedule(plan.get("protocol"), cohort, release)
    if digest(plan) != digest(linked):
        raise ValueError("Changed E1 schedule or case definitions")
    raw = Path(outcomes).read_bytes()
    if not _sha(adjudications_digest) or hashlib.sha256(raw).hexdigest() != adjudications_digest:
        raise ValueError("E1 adjudications digest mismatch")
    records = (
        json.loads(line.decode("utf-8"), object_pairs_hook=_unique_fields) for line in raw.splitlines()
    )
    result = analyze(linked, records, expected_digest=expected_digest)
    result["adjudications_digest"] = adjudications_digest
    return result
