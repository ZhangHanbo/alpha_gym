"""Generate the sharded dual-Franka composition benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from alpha_gym.benchmarks.causal_dual_franka_composition.dataset import generate_dataset
from alpha_gym.benchmarks.causal_dual_franka_composition.plans import (
    DEFAULT_SEED_NAMESPACE,
    MAX_GENERATION_ATTEMPTS,
)
from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import ROLLOUT_RECIPE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-replicas", type=int, default=50)
    parser.add_argument("--eval-replicas", type=int, default=50)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--seed-namespace", default=DEFAULT_SEED_NAMESPACE)
    parser.add_argument(
        "--rollout-recipe",
        choices=("franka_nominal_v1", ROLLOUT_RECIPE),
        default=ROLLOUT_RECIPE,
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-generation-attempts", type=int, default=MAX_GENERATION_ATTEMPTS)
    parser.add_argument("--min-free-gib", type=float, default=12.0)
    args = parser.parse_args()
    metadata = generate_dataset(
        args.output,
        train_replicas=args.train_replicas,
        eval_replicas=args.eval_replicas,
        max_episodes=args.max_episodes,
        shard_size=args.shard_size,
        stride=args.stride,
        seed_namespace=args.seed_namespace,
        rollout_recipe=args.rollout_recipe,
        workers=args.workers,
        max_generation_attempts=args.max_generation_attempts,
        min_free_gib=args.min_free_gib,
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
