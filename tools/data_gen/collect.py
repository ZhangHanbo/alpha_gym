"""CLI: collect demonstrations for a registered task.

Examples:
    python -m tools.data_gen.collect \\
        --task object_centric.franka_tabletop \\
        --method scripted --episodes 5 --out /tmp/franka_tabletop

    python -m tools.data_gen.collect \\
        --task object_centric.libero_spatial_0 \\
        --method ingest --adapter libero_hdf5 \\
        --upstream third_party/LIBERO/datasets/libero_spatial/pick_up_*.hdf5 \\
        --episodes 50 --out /tmp/libero_spatial_0
"""

from __future__ import annotations

import argparse
from pathlib import Path

from alpha_gym.baselines.data_gen import collect


def main() -> None:
    p = argparse.ArgumentParser(description="alpha_gym demonstration collector")
    p.add_argument("--task", required=True, help="registered task_id, e.g. object_centric.franka_tabletop")
    p.add_argument("--method", required=True, choices=("scripted", "teleop", "ingest"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--instruction", default=None, help="language instruction (free-form)")
    p.add_argument("--upstream", type=Path, default=None,
                   help="for --method ingest: path to upstream demo file")
    p.add_argument("--adapter", default=None,
                   choices=("libero_hdf5", "robocasa_hdf5", "rlds_tfrecord", "dexgraspnet_npz"),
                   help="for --method ingest")
    p.add_argument("--driver", default=None,
                   help="for --method teleop: keyboard | spacemouse | quest3 | gello | scripted_replay")
    p.add_argument("--accept-failed", action="store_true",
                   help="keep episodes that did not satisfy the success predicate")
    args = p.parse_args()

    teleop_driver = None
    if args.method == "teleop":
        if args.driver is None:
            raise SystemExit("--method teleop requires --driver")
        from alpha_gym.baselines.teleop import get as get_driver
        teleop_driver = get_driver(args.driver)()

    ds = collect(
        task_id=args.task,
        method=args.method,
        out=args.out,
        n_episodes=args.episodes,
        language_instruction=args.instruction,
        teleop_driver=teleop_driver,
        upstream_path=args.upstream,
        adapter_name=args.adapter,
        accept_failed=args.accept_failed,
    )
    print(f"[collect] wrote {len(ds.episodes)} episodes to {args.out}")


if __name__ == "__main__":
    main()
