"""Certify the E0.7 controls and compare them to the pinned E0.6 native reference."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from ..cases.route_cohort import ARMS, DEV, SEEDS
from ..harness.adapters.franka_route import ROUTES
from ..recording import sha
from ..util import digest, rows, write
from .route_acquisition import pinned
from .route_analysis import _check_trace, assess
from .route_controls import CELLS, code, direct, matches_source, upstream
from .route_execution import POLICIES, select


def journal_coverage(folder, trials):
    """Count incomplete commands and known safety events, including failed process prefixes."""
    coverage = Counter(commands=0, observations=0, unsafe=0, unknown=0)
    for r in trials:
        path = folder / f"{r['key']}-{r['arm']}.jsonl"
        if sha(path) != r["trace"]:
            raise ValueError("Changed native trace")
        if r["status"] != "error":
            _check_trace(folder, r)
            coverage.update(commands=r["steps"], observations=r["steps"], unsafe=int(r["safety"]))
            continue
        coverage.update(unknown=1)
        unsafe = False
        for event in rows(path, partial=True):
            if "command" in event:
                coverage.update(commands=1)
            elif "safety" in event:
                coverage.update(observations=1)
                unsafe |= event["safety"] is True
        coverage.update(unsafe=int(unsafe))
    return dict(coverage)


def contrast(left, right, metric="success"):
    if len(left) != len(right) or any(a["key"] != b["key"] for a, b in zip(left, right)):
        raise ValueError("Nonmatched contrast")
    counts = Counter(wins=0, losses=0, both=0, neither=0, unknown=0)
    for a, b in zip(left, right):
        if a["status"] != "observed" or b["status"] != "observed":
            counts["unknown"] += 1
            continue
        x, y = (r["success"] if metric == "success" else r["score"][metric] for r in (a, b))
        counts[
            {(True, True): "both", (False, False): "neither", (True, False): "wins", (False, True): "losses"}[
                x, y
            ]
        ] += 1
    return dict(counts)


def execution_pairs(dev, results):
    paired = {}
    for family in DEV:
        groups: dict[int, dict] = {}
        for r in dev:
            if r["family"] != family:
                continue
            trial = results[r["key"]]
            groups.setdefault(r["parent"], {})[r["condition"]] = trial.get("success")
        paired[family] = dict(
            parents=len(groups),
            both=sum(c["base"] is True and c["swap"] is True for c in groups.values()),
            sham_same_outcome=sum(c["base"] is not None and c["base"] == c["sham"] for c in groups.values()),
        )
    return paired


def compare(dev, original, interventions, states):
    expected = [(r["key"], name) for r in dev for name in CELLS]
    if [(r["key"], r["arm"]) for r in interventions] != expected:
        raise ValueError("Missing or extra intervention slot")
    cells = {name: [r for r in interventions if r["arm"] == name] for name in CELLS}
    original_rgb = {r["key"]: r for r in original if r["arm"] == "rgb"}
    verified = 0
    matched = 0
    for i, row in enumerate(dev):
        key = row["key"]
        baseline = original_rgb[key]
        for name in CELLS:
            item = cells[name][i]
            if item["status"] != "observed":
                continue
            if digest(item["choice"]) != item["decision"] or item["score"] != assess(
                row, states[key], item["choice"]
            ):
                raise ValueError("Changed intervention label")
        repeat = cells["native"][i]
        verified += int(
            repeat["status"] == "observed"
            and repeat["initial"] == states[key]["rgb"]
            and all(repeat.get(k) == v for k, v in baseline.items() if k != "arm")
        )
        for original_name, forced_name in (("native", "direct"), ("unshadowed", "unshadowed_direct")):
            a, b = cells[original_name][i], cells[forced_name][i]
            matched += int(
                a["status"] == b["status"] == "observed"
                and a["initial"] == b["initial"]
                and matches_source(a["choice"], b["choice"])
            )
    counts = {}
    for name, items in cells.items():
        observed = [r for r in items if r["status"] == "observed"]
        counts[name] = dict(
            n=len(items),
            errors=len(items) - len(observed),
            hits=sum(r["score"]["correct"] for r in observed),
            completed=sum(r["success"] for r in observed),
            refused_before_action=sum(r["steps"] == 0 and r["controller"] == "refused" for r in observed),
            failures=dict(
                Counter(r["failure"] or r["reason"] or r["controller"] for r in observed if not r["success"])
            ),
            pairs=execution_pairs(dev, {r["key"]: r for r in items}),
        )

    def paired(a, b, metric="success"):
        result = {"all": contrast(cells[a], cells[b], metric)}
        for side in ROUTES:
            left, right = [[v for row, v in zip(dev, cells[c]) if row["route"] == side] for c in (a, b)]
            result[side] = contrast(left, right, metric)
        return result

    return dict(
        counts=counts,
        source_matches=matched,
        exact_native_repeats=verified,
        provisional=matched != 2 * len(dev) or verified != len(dev),
        learned_vs_direct=paired("native", "direct"),
        learned_vs_direct_without_shadows=paired("unshadowed", "unshadowed_direct"),
        shadow_off_vs_on=paired("unshadowed", "native"),
        shadow_off_vs_on_decision=paired("unshadowed", "native", "correct"),
    )


def analyze(root, pin):
    folder = root / "controls-v2"
    data = pinned(folder / "results.json", pin)
    plan, audits, frozen, choices, original = upstream(root, data["report"])
    model = next(m for m in frozen["models"] if m["arm"] == "rgb" and m["seed"] == SEEDS[0])
    if (
        data["code"] != code()
        or data["model"] != digest(model)
        or data["direct_model"] != digest(direct(model))
    ):
        raise ValueError("Intervention version or model mismatch")
    dev = select(plan["schedule"], False)
    states = {r["key"]: r for r in audits}
    main = original["results"]
    results = compare(dev, main, data["results"], states)
    primary = {name: {r["key"]: r for r in main if r["arm"] == name} for name in POLICIES}
    agreements = {}
    for a, b in [("rgb", "teacher"), ("no_size", "constant")]:
        agreements[f"{a}_vs_{b}"] = {
            k: sum(
                primary[a][key].get(k) is not None and primary[a][key][k] == primary[b][key].get(k)
                for key in primary[a]
            )
            for k in ("decision", "trace")
        }
    decisions = {
        a: len({digest([r["decision"] for r in choices if r["seed"] == s and r["arm"] == a]) for s in SEEDS})
        for a in ARMS
    }
    report = dict(
        schema="alpha_gym.franka.route-controls/v1",
        scope="exposed_development_only",
        protocol=data["report"],
        controls=pin,
        settled=pinned(root / "acquisition/private.json", frozen["acquisition"])["geometry"],
        original_coverage=journal_coverage(root / "execution", main),
        control_coverage=journal_coverage(folder, data["results"]),
        identical=agreements,
        distinct_decision_vectors=decisions,
        original_pairs={a: execution_pairs(dev, v) for a, v in primary.items()},
        original_rgb_vs_no_size=contrast(list(primary["rgb"].values()), list(primary["no_size"].values())),
        **results,
    )
    path = folder / "evidence.json"
    if path.exists():
        raise FileExistsError(path)
    write(path, report)
    return digest(report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--expected-digest", required=True)
    args = parser.parse_args(argv)
    print(analyze(args.root, args.expected_digest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
