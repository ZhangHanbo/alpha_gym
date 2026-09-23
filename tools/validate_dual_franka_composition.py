"""Run the full roblearn-data G2 audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from alpha_gym.benchmarks.causal_dual_franka_composition.validate import validate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    audit = validate_dataset(
        args.root,
        require_complete_population=not args.allow_partial,
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
