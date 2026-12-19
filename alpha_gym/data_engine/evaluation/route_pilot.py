"""Reproduce the local, prespecified development route study. Each stage requires its parent's pin."""

import argparse
from pathlib import Path

from ..cases.route_cohort import plan
from ..util import digest, write
from .route_acquisition import acquire


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "acquire", "fit", "predict", "execute", "replay", "report"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--census", type=Path)
    parser.add_argument("--expected-digest")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    root, pin, stage = args.root, args.expected_digest, args.stage
    if stage in ("plan", "acquire") and not args.census:
        parser.error("Pass the historical Franka --census directory")
    if stage != "plan" and not pin:
        parser.error("Pass the independently retained --expected-digest for the previous stage")
    if stage == "plan":
        root.mkdir(parents=True, exist_ok=False)
        data = plan(args.census)
        write(root / "assignment.json", data)
        if not data["geometry"]["passed"]:
            raise ValueError("Geometric overlap. Keep rejected assignment for review.")
        result = digest(data)
    elif stage == "acquire":
        result = acquire(root, args.census, pin, args.workers)
    elif stage in ("fit", "predict"):
        from .route_study import predict_all, train

        result = (train if stage == "fit" else predict_all)(root, pin)
    elif stage in ("execute", "replay"):
        from .route_execution import run

        result = run(root, pin, args.workers, replay=stage == "replay")
    else:
        from .route_analysis import report

        result = report(root, pin)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
