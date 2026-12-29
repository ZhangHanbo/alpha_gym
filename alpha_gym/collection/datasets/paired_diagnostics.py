"""Public-only research views from verified development trials. Never a release."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..evaluation.counterfactuals import inspect_branches
from ..tasks import validate_pairs
from ..util import read, write
from .export import export


def diagnostic_views(root, output):
    root = Path(root)
    manifest = validate_pairs(read(root / "manifest.json"))
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=False)
    matched: list[Path] = []
    positive = []
    sources = {r["id"]: r for r in manifest["records"] if r["role"] in ("search", "validation")}
    skipped = []
    for item in inspect_branches(root, manifest):
        key = item["case"]
        row = sources[key]
        if set(item.get("matched", [])) == {"adjust", "replan"}:
            matched.extend(root / "branches" / key / strategy for strategy in ("retry", "adjust", "replan"))
        else:
            skipped.append(key)
        # A separate continuous replay is eligible even if the branch comparison failed.
        if item.get("responses", {}).get("continuous", {}).get("recovered"):
            path = (
                root / row["case"]["env_id"] / row["role"] / "D" / key
                if item["source"] == "D"
                else root / "continuous" / key
            )
            positive.append(path)
    report = dict(matched=len(matched) // 3, continuous=len(positive), unmatched=len(skipped))
    for key, paths in (("preference", matched), ("agent_recovery", positive)):
        report[key] = export(paths, directory / key, key, "robot_rgbd", diagnostic=True)
    write(directory / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    print(diagnostic_views(**vars(parser.parse_args())))
