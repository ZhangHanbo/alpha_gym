"""CLI: teleop one or more episodes for a task and save to LeRobot v2.

Example:
    python -m tools.data_gen.teleop \\
        --task object_centric.franka_tabletop --device keyboard \\
        --episodes 3 --out /tmp/teleop_demos
"""

from __future__ import annotations

import argparse
from pathlib import Path

from alpha_gym.baselines.dataset_io import AlphaGymDataset
from alpha_gym.baselines.teleop import get as get_driver
from alpha_gym.baselines.teleop.recorder import record_episode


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
    args = p.parse_args()

    DriverCls = get_driver(args.device)
    if args.device == "scripted_replay":
        if args.src is None:
            raise SystemExit("--device scripted_replay requires --src")
        driver = DriverCls(src=args.src)
    else:
        driver = DriverCls()

    from alpha_gym.benchmarks._spec import make_backend
    from alpha_gym.benchmarks import get as get_spec

    spec = get_spec(args.task)
    backend = make_backend(spec)

    ds = AlphaGymDataset(root=args.out)
    try:
        for i in range(args.episodes):
            ep = record_episode(backend, driver,
                                max_steps=spec.horizon,
                                language_instruction=args.instruction,
                                seed=i)
            ds.add(ep)
    finally:
        backend.close()
    ds.save()
    print(f"[teleop] wrote {len(ds.episodes)} episodes to {args.out}")


if __name__ == "__main__":
    main()
