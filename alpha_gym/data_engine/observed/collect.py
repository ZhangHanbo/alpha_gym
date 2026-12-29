"""Collect paired training-only diagnostic probes with a fixed, non-adaptive design."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from alpha_gym.collection.execution.host import attempt
from alpha_gym.collection.tasks import generate_cases, registered

from .bridge import Pilot

TASK = "libero_classic/libero_goal/8"
PROFILES = ("robot_rgbd", "benchmark_rgb")


def probes() -> list[dict]:
    rows = generate_cases([registered(TASK)], scenes_per_task=28)["records"]
    chosen = [r for r in rows if r["track"] == "train" and r["role"] == "pilot"]
    if [r["ordinal"] for r in chosen] != [0, 1, 2, 3]:
        raise ValueError("unexpected diagnostic split")
    return chosen[1:]


def collect(root: Path, profile: str) -> list[dict]:
    if profile not in PROFILES:
        raise ValueError("unsupported sensor profile")
    root = root.absolute()
    if root.resolve() != root:
        raise ValueError("indirect output directory")
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    rows = []
    for row in probes():
        directory = root / str(row["ordinal"])
        directory.mkdir()
        for name, blocked in (("clear", False), ("withheld", True)):
            trace = directory / (name + ".jsonl")
            result = attempt(
                row,
                directory / name,
                profile=profile,
                phase="diagnostic",
                producer_fn=Pilot(trace, blocked),
                producer="agent",
            )
            sample = {
                "ordinal": row["ordinal"],
                "profile": profile,
                "case": row["id"],
                "condition": name,
                **{k: result.get(k) for k in ["status", "steps", "success", "reset", "digest", "error_type"]},
            }
            print(json.dumps(sample, sort_keys=True), flush=True)
            rows.append(sample)
            with (root / "attempts.jsonl").open("a", encoding="utf8") as stream:
                stream.write(json.dumps(sample, sort_keys=True) + "\n")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    args = parser.parse_args(argv)
    rows = collect(args.root, args.profile)
    if any(not v["digest"] or v["status"] == "error" for v in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
