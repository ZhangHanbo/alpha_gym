"""Verify the new-family RGB comparison against the acquisition and live action journals."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from ..cases.franka_replication import FAMILIES
from ..cases.route_cohort import SEEDS
from ..harness.adapters.franka_photometry import calibrate, correct
from ..util import digest, write
from .route_acquisition import image, image_pin, pinned
from .route_analysis import assess, paired
from .route_evidence import contrast, journal_coverage
from .route_replication import VIEWS, implementation, schedule
from .route_study import load_models, policy


def summarize(records, trials):
    if [(r["key"], r["arm"]) for r in trials] != [(r["key"], name) for r in records for name in VIEWS]:
        raise ValueError("Incomplete paired replication")
    groups = {name: [r for r in trials if r["arm"] == name] for name in VIEWS}
    summaries = {}
    for name, group in groups.items():
        scores = []
        for row, trial in zip(records, group, strict=True):
            score = (
                trial["score"]
                if trial["status"] == "observed"
                else dict(correct=False, target_hit=False, route_hit=False, tool="unknown", selected=None)
            )
            scores.append(dict(**row, **score, completed=trial.get("success") is True))

        def subset(items):
            pairs = {(r["parent"], r["condition"]) for r in items if r["completed"]}
            return dict(
                **paired(items),
                completed=sum(r["completed"] for r in items),
                both_completed=sum((p, "swap") in pairs for p, k in pairs if k == "base"),
            )

        summaries[name] = dict(
            total=subset(scores),
            families={f: subset([r for r in scores if r["family"] == f]) for f in FAMILIES},
            errors=sum(r["status"] == "error" for r in group),
            failures=dict(
                Counter(
                    r.get("reason") or r.get("failure") or r.get("controller")
                    for r in group
                    if r["status"] == "observed" and not r["success"]
                )
            ),
        )
    return dict(
        views=summaries,
        decision=contrast(groups["calibrated"], groups["raw"], "correct"),
        completion=contrast(groups["calibrated"], groups["raw"]),
    )


def report(root, pin):
    folder = root / "replication"
    out = folder / "rollouts"
    data = pinned(out / "results.json", pin)
    capture = pinned(folder / "acquired.json", data["acquisition"])
    plan = pinned(folder / "plan.json", capture["plan"])
    if (
        plan["schedule"] != schedule()
        or plan["code"] != implementation()
        or not plan["proposed"]["passed"]
        or not capture["settled"]["passed"]
    ):
        raise ValueError("Replication plan or isolation changed")
    _, _, frozen, _ = load_models(root, plan["frozen"])
    model = next(m for m in frozen["models"] if m["arm"] == "rgb" and m["seed"] == SEEDS[0])
    pairs = calibrate(
        image(root / "acquisition/train" / f"{i:03d}.npy", rgb)
        for i, rgb in enumerate(frozen["training_frames"])
    )
    if pairs != plan["calibration"] or data["model"] != digest(model):
        raise ValueError("Unregistered palette or checkpoint")
    records = plan["schedule"]
    results = data["results"]
    summary = summarize(records, results)
    for i, (row, audit) in enumerate(zip(records, capture["audits"], strict=True)):
        if row["key"] != audit["key"]:
            raise ValueError("Wrong scene at scoring")
        raw = image(folder / f"{row['key']}.npy", audit["rgb"])
        for trial, frame in zip(results[2 * i : 2 * i + 2], (raw, correct(raw, pairs)), strict=True):
            if trial["status"] != "observed":
                continue
            decision = policy(frame, model)
            if (
                trial["initial"] != image_pin(frame)
                or trial["choice"] != decision
                or trial["decision"] != digest(decision)
                or trial["score"] != assess(row, audit, decision)
            ):
                raise ValueError("First-pick prediction or native adjudication changed")
    coverage = journal_coverage(out, results)
    result = dict(
        schema="alpha_gym.route-photometry/v1",
        scope="new_development_families",
        acquisition=data["acquisition"],
        execution=pin,
        calibration=pairs,
        settled=capture["settled"],
        coverage=coverage,
        provisional=bool(coverage["unknown"]),
        **summary,
    )
    path = folder / "report.json"
    if path.exists():
        raise FileExistsError(path)
    write(path, result)
    return digest(result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--expected-digest", required=True)
    args = parser.parse_args(argv)
    print(report(args.root, args.expected_digest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
