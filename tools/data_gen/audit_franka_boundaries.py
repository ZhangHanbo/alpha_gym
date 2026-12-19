"""E0.4 private diagnostics. Ground truth never enters training or control."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from alpha_gym.data_engine.cases import example
from alpha_gym.data_engine.datasets import decisions
from alpha_gym.data_engine.datasets.verify import verify
from alpha_gym.data_engine.harness.adapters.franka import ATOMIC_PATH
from alpha_gym.data_engine.util import digest, read, rows, write


def _pickup(objects, source):
    """Upright cubes rest on one plane, so initial centre height orders their side lengths."""
    matches = [
        name for name, v in objects.items() if np.linalg.norm(np.subtract(v["pose_wxyz"][:2], source)) <= 0.01
    ]
    if len(matches) != 1:
        return "unmatched"
    tallest = max(objects, key=lambda name: objects[name]["pose_wxyz"][2])
    return "largest" if matches[0] == tallest else "other"


def grounding(root):
    summary = []
    for i in [*range(4, 24), *range(28, 32)]:
        key = example(0, i)["id"]
        path = root / "search/episodes" / key / "00" if i < 24 else root / "production/episodes" / key
        result = verify(path)
        if result["case"] != key or result["profile"] != "benchmark_rgb":
            raise ValueError("Unexpected grounding episode")
        commands = rows(path / "public/calls.jsonl")
        plan = next((c for c in commands if c["tool"] == "plan_motion"), None)
        world = next(rows(path / "private/world.jsonl"))["world"]
        if digest(world) != result["reset"]:
            raise ValueError("Wrong starting state")
        target = "no_initial_plan"
        if plan and plan["start_step"] == 0:
            target = _pickup(world["objects"], plan["arguments"]["source"]["xy"])
        receipts = list(rows(path / "public/receipts.jsonl"))
        reason = receipts[-1]["result"].get("reason") if receipts else None
        summary.append(dict(case=key, target=target, success=result["success"], reason=reason))
    return summary


def _trial(path, key, variant):
    if (path / "failure.json").is_file():
        return dict(status="error", reason=read(path / "failure.json")["reason"])
    if not (path / "result.json").is_file():
        return dict(status="missing")
    result = verify(path)
    public = path / "public"
    expected = ["carry"] if variant == 0 else list(ATOMIC_PATH)
    if (
        result["case"] != key
        or result["profile"] != "benchmark_rgb"
        or result["phase"] != "diagnostic"
        or read(public / "program.json")["calls"] != expected
    ):
        raise ValueError("Unexpected program or pilot")
    targets = []
    for record in decisions(public):
        target = record["target"]
        target["arguments"].pop("plan_id", None)
        targets.append(dict(tool=target["tool"], label=digest(target)))
    commands = list(rows(public / "actions.jsonl"))
    return dict(
        status="sealed",
        success=result["success"],
        reset=result["reset"],
        frame=next(rows(public / "observations.jsonl"))["frame"]["sha256"],
        requested=digest([a["requested"] for a in commands]),
        native=digest([a["action"] for a in commands]),
        applied=digest([r["applied"] for r in rows(path / "private/effects.jsonl")]),
        steps=result["steps"],
        targets=targets,
    )


def comparison(root):
    pairs: list[dict] = []
    variation = []
    for variant in range(2):
        labels: dict[int, list[dict]] = defaultdict(list)
        for i in range(4):
            key = example(0, i)["id"]
            if variant == 0:
                pairs.append(dict(case=key, attempts=[]))
            trial = _trial(root / f"boundary-{variant}/episodes" / key, key, variant)
            pairs[i]["attempts"].append(trial)
            for j, item in enumerate(trial.get("targets", [])):
                labels[j].append(item)
        variation.append(
            [
                dict(
                    ordinal=j,
                    tools=dict(Counter(x["tool"] for x in values)),
                    labels=len({x["label"] for x in values}),
                )
                for j, values in labels.items()
            ]
        )
    for row in pairs:
        a, b = row["attempts"]
        if a["status"] == b["status"] == "sealed":
            row["equal"] = {
                k: a[k] == b[k] for k in ("reset", "frame", "requested", "native", "applied", "success")
            }
    return dict(pairs=pairs, variation=variation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = comparison(args.root)
    write(args.output, dict(data, grounding=grounding(args.root)))
    return int(any("equal" not in r or not all(r["equal"].values()) for r in data["pairs"]))


if __name__ == "__main__":
    raise SystemExit(main())
