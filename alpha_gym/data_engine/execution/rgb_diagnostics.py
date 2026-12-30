"""Small, separate RGB control runs. No top-drawer or production qualification."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from ..cases import example
from ..datasets.verify import require, verify
from ..harness.registry import registry
from ..planning.paired import public_programs
from ..planning.regression import programs
from ..tasks import generate_pairs
from ..util import digest, read, write
from .host import attempt

PROFILE = "benchmark_rgb"


def _examples(environment):
    if environment == "dual_franka":
        conditional = public_programs(environment, PROFILE, "placed")["C"]
        for row in generate_pairs()["records"][:2]:
            yield row, conditional
    elif environment == "libero_classic":
        specs = registry(environment, PROFILE, toolset="skills")
        for pilot, goal in ((3, "opened"), (4, "placed")):
            yield example(pilot, 0), asdict(next(programs(goal, PROFILE, specs, {})))
    else:
        raise ValueError("Unsupported RGB comparison")


def run(root, environment):
    folder = Path(root) / "rgb" / environment
    reports = []
    for row, program in _examples(environment):
        path = folder / row["id"]
        if not path.exists():
            attempt(row, path, frozen=program, profile=PROFILE, phase="diagnostic")
        result = verify(path)
        public = path / "public"
        require(
            read(path / "metadata.json")["row"] == row
            and result["profile"] == PROFILE
            and result["program"] == digest(program)
            and result["phase"] == "diagnostic"
            and result["public_only"]
            and not (public / "calibration.jsonl").exists()
            and not any(public.rglob("depth-*")),
            "Expected an isolated RGB diagnostic",
        )
        reports.append(
            {k: result[k] for k in ("case", "profile", "steps", "decisions", "success", "status", "digest")}
        )
    write(folder / "report.json", reports)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("environment", choices=("dual_franka", "libero_classic"))
    print(run(**vars(parser.parse_args())))
