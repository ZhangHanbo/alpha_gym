"""CLI: teleop one or more episodes for a task and save to LeRobot v2.

Thin wrapper over ``alpha_gym.baselines.data_gen.collect(method="teleop")``
so interactive collection goes through the same validated + provenance-
tagged Recorder path as scripted/ingest collection (episodes are checked
by the validator; rejects land in ``<out>/_rejected/``).

Example:
    python -m tools.data_gen.teleop \\
        --task object_centric.franka_tabletop --device keyboard \\
        --episodes 3 --out demos/franka_tabletop
"""

from __future__ import annotations

import argparse
from pathlib import Path

from alpha_gym.baselines.data_gen import collect
from alpha_gym.baselines.teleop import get as get_driver


def main() -> None:
    p = argparse.ArgumentParser(description="alpha_gym teleop recorder")
    p.add_argument("--task", required=True)
    p.add_argument("--device", required=True,
                   choices=("keyboard", "spacemouse", "quest3", "gello",
                            "kinematic_twin", "aloha_leader", "scripted_replay"))
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--instruction", default=None)
    p.add_argument("--src", type=Path, default=None,
                   help="for --device scripted_replay: source dataset path")
    p.add_argument("--accept-failed", action="store_true",
                   help="keep episodes whose success predicate never fired")
    p.add_argument("--fps", type=int, default=30)
    args = p.parse_args()

    DriverCls = get_driver(args.device)
    if args.device == "scripted_replay":
        if args.src is None:
            raise SystemExit("--device scripted_replay requires --src")
        driver = DriverCls(src=args.src)
    else:
        driver = DriverCls()

    ds = collect(
        args.task,
        method="teleop",
        teleop_driver=driver,
        out=args.out,
        n_episodes=args.episodes,
        language_instruction=args.instruction,
        accept_failed=args.accept_failed,
        fps=args.fps,
    )
    print(f"[teleop] wrote {len(ds.episodes)} episodes to {args.out}")


if __name__ == "__main__":
    main()
