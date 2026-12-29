"""Offline training-only problem definition. No foreign SDK or private observations."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

TASKS = frozenset({"libero_classic/libero_goal/8", "libero_classic/libero_goal/8@service"})
PROFILES = frozenset({"robot_rgbd", "benchmark_rgb"})
CHECKS = ("archive", "clock", "decision", "pair", "consumer", "recovery")


def fingerprint(value: object) -> str:
    wire = json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(wire.encode()).hexdigest()


def require_hash(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("expected a lowercase SHA-256 digest")
    return value


def describe_problem(
    *, task: str, profile: str, source: str, suite: str, baseline: str, split: str, scene_keys: list[str]
) -> dict[str, Any]:
    """Export only a bounded engineering gap. The caller supplies audited training keys."""
    if (
        split != "train"
        or not isinstance(task, str)
        or task not in TASKS
        or not isinstance(profile, str)
        or profile not in PROFILES
        or type(scene_keys) is not list
        or not 1 <= len(scene_keys) <= 4096
    ):
        raise ValueError("unsupported training scope")
    keys = sorted(require_hash(k) for k in scene_keys)
    if len(keys) != len(set(keys)):
        raise ValueError("missing or duplicate training identity")
    return {
        "schema": "alpha.engineering.problem/1",
        "domain": "alpha_gym",
        "task": task,
        "split": split,
        "profile": profile,
        "scenes": keys,
        "source": require_hash(source),
        "suite": require_hash(suite),
        "baseline": require_hash(baseline),
        "checks": list(CHECKS),
    }


def training_problem(episode: Path, *, source: str, suite: str, baseline: str) -> dict[str, Any]:
    """Verify the physical run in the host process. Return no scene state or instruction."""
    from alpha_gym.collection.datasets.verify import verify
    from alpha_gym.collection.util import read

    result = verify(episode)
    row = read(episode / "metadata.json")["row"]
    audit = read(episode / "audit.json")
    if (
        row["role"] != "production"
        or row.get("track") != "train"
        or result["phase"] != "collection"
        or result["public_only"] is not True
        or result["qualified"] is not True
        or audit["safe"] is not True
        or audit.get("cross_edition_checked") is not True
    ):
        raise ValueError("only an audited production training scene is admissible")
    return describe_problem(
        task=row["task_ref"],
        profile=result["profile"],
        split=row["track"],
        source=source,
        suite=suite,
        baseline=baseline,
        scene_keys=[result["reset"]],
    )


def main(argv: list[str] | None = None) -> None:
    import argparse

    cli = argparse.ArgumentParser(description="Print a verified, redacted engineering problem")
    cli.add_argument("episode", type=Path)
    for key in ("source", "suite", "baseline"):
        cli.add_argument("--" + key, required=True)
    print(json.dumps(training_problem(**vars(cli.parse_args(argv))), sort_keys=True))


if __name__ == "__main__":
    main()
