"""Run a frozen-producer actuator replay diagnostic for selected episodes."""

import argparse
import json
from pathlib import Path

from alpha_gym.benchmarks.causal_dual_franka_composition.format import atomic_write_json, read_jsonl
from alpha_gym.benchmarks.causal_dual_franka_composition.replay import replay_episode_commands


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--episode-id")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        row
        for shard in sorted(args.root.glob("shards/shard_*"))
        for row in read_jsonl(shard / "episodes.jsonl")
        if args.episode_id is None or row["episode_id"] == args.episode_id
    ]
    if not rows:
        raise ValueError("no matching published episodes")
    results = [replay_episode_commands(args.root, row) for row in rows]
    result = {
        "status": "PASS" if all(row["status"] == "PASS" for row in results) else "FAIL",
        "episodes": results,
    }
    atomic_write_json(args.output, result)
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
