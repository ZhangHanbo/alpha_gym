"""CLI: validate a LeRobot v2 dataset on disk.

Loads, schema-checks every episode, and prints a brief report. Intended
for CI: exits 1 on any validation error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from alpha_gym.baselines.data_gen.validator import ValidationError, validate


def main() -> None:
    p = argparse.ArgumentParser(description="Validate a alpha_gym/LeRobot v2 dataset.")
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()

    try:
        report = validate(args.root)
    except ValidationError as exc:
        print(f"[validate] FATAL: {exc}", file=sys.stderr)
        sys.exit(1)

    print(report)
    if not report.ok:
        for err in report.errors:
            print(f"  - {err}", file=sys.stderr)
        sys.exit(1)
    print(f"[validate] OK: {report.n_episodes} episodes, {report.total_frames} frames")


if __name__ == "__main__":
    main()
