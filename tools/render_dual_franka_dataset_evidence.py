"""Render synchronized three-camera G2 evidence for every available split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from alpha_gym.benchmarks.causal_dual_franka_composition.render import render_visual_evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--episodes-per-split", type=int, default=1)
    args = parser.parse_args()
    result = render_visual_evidence(
        args.root,
        episodes_per_split=args.episodes_per_split,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
