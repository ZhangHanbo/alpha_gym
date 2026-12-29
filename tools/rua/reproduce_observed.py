"""Recompute the published engineering pilot from its fixed, redacted observations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import median

from alpha_gym.data_engine.observed.scorecard import score

ROOT = Path(__file__).resolve().parents[2] / "docs" / "experiments" / "observed-v1"
FILES = {
    "consumers.json": "a9c3f0c69dd267c28291ddaeeefe4235ebaf08fa48c39e19b06504745c86088e",
    "measurements.jsonl": "e604cf4dafef5843d7c227a223381e387b31264e481a67d197434acc84252929",
    "paired.json": "6a413591894376678c7b8878074d00586387d249424bb1f6c4c97c61f7ee1d7c",
}


def _read(root, name):
    data = (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != FILES[name]:
        raise ValueError(f"Unexpected pilot bytes in {name}")
    return data


def _cohort(part, profile):
    rows = part["pairs"]
    data = part["dataset"]
    if (
        data["profile"] != profile
        or data["published"] is not False
        or len(rows) != data["episodes"]
        or {row["slot"] for row in rows} != {1, 2, 3, 4}
        or data["episodes"] != 4
        or part["outcomes"]["paired"]["total"] != 4
        or part["outcomes"]["paired"]["successes"] != 4
        or part["actions"] != data["steps"]
        or sum(row["public"]["steps"] for row in rows) != data["steps"]
        or part["frames"] != data["steps"] + data["episodes"]
    ):
        raise ValueError("Incomplete paired cohort")
    for row in rows:
        for channel in ("public", "expert"):
            obs = row[channel]
            if (
                obs["steps"] != round(20 * obs["seconds"])
                or min(obs["idle_steps"], obs["excluded_steps"]) < 0
                or obs["steps"] - obs["excluded_steps"] - obs["idle_steps"] != round(20 * obs["active_s"])
            ):
                raise ValueError("Inconsistent LIBERO active time")
    return [[r["operations"], r["public"]["active_s"], r["expert"]["active_s"]] for r in rows]


def reproduce(root: Path = ROOT):
    records = [json.loads(row) for row in _read(root, "measurements.jsonl").splitlines()]
    diagnostic = score(records)
    scale = {}
    consumers = json.loads(_read(root, "consumers.json"))["cohorts"]
    for item in consumers.values():
        if (
            item["controls"] != item["dataset"]["steps"]
            or item["torch"]["controls"] != item["controls"]
            or item["rigo"]["decisions"] != item["dataset"]["decisions"]
        ):
            raise ValueError("Reader disagrees with archive")
    for profile, pair in json.loads(_read(root, "paired.json")).items():
        suffix = "rgbd" if profile == "robot_rgbd" else "rgb"
        for stage, role in (("baseline", "short"), ("extended", "long")):
            if consumers[f"{role}-{suffix}"]["dataset"] != pair[stage]["dataset"]:
                raise ValueError("Unmatched consumer snapshot")
        short = _cohort(pair["baseline"], profile)
        long = _cohort(pair["extended"], profile)
        base = [median(col) for col in zip(*short, strict=True)]
        ratios = [[v / b for v, b in zip(sample, base, strict=True)] for sample in long]
        scale[profile] = {
            "matched": sum(min(row) >= 10 for row in ratios),
            "denominator": len(ratios),
            "columns": ["operations", "public_active_s", "expert_active_s"],
            "reference": base,
            "ratios": [[round(v, 4) for v in row] for row in ratios],
        }
    return {"diagnostic": diagnostic, "scale": scale}


if __name__ == "__main__":
    print(json.dumps(reproduce(), sort_keys=True, indent=2))
