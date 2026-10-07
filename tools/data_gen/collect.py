"""Collect scripted dual-arm rollouts; use dedicated experts for successful demonstrations."""

from __future__ import annotations

import argparse
from pathlib import Path

from alpha_gym.baselines.data_gen import collect
from alpha_gym.benchmarks import get
from alpha_gym.benchmarks.evaluation.runner import load_policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--policy", default="zero", help="zero | scripted:<registered name> | bc:<path>")
    parser.add_argument("--instruction", default=None)
    parser.add_argument("--accept-failed", action="store_true")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    factory, _ = load_policy(args.policy)
    dataset = collect(
        args.task,
        method="scripted",
        policy=factory(get(args.task)),
        out=args.out,
        n_episodes=args.episodes,
        language_instruction=args.instruction,
        accept_failed=args.accept_failed,
    )
    print(f"[collect] wrote {len(dataset.episodes)} episodes to {args.out}")


if __name__ == "__main__":
    main()
