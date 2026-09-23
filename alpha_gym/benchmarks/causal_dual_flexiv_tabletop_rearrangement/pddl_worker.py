"""Isolated PDDLStream/Fast Downward worker.

This module intentionally runs in a subprocess. PDDLStream's upstream
translator mutates ``sys.path`` and ``sys.argv`` at import time; containing
that behavior here keeps the alpha_gym process and its ``tools`` namespace
stable.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

RESULT_PREFIX = "ALPHA_GYM_PDDL_RESULT="


def _one_token(kind: str, *key: object) -> tuple[str]:
    return (f"{kind}[{','.join(str(value) for value in key)}]",)


def solve(checkout: Path, *, max_time_s: float) -> dict[str, object]:
    translate = checkout / "downward/builds/release/bin/translate"
    if not (checkout / "pddlstream").is_dir():
        raise FileNotFoundError(f"PDDLStream package missing under {checkout}")
    if not translate.is_dir():
        raise FileNotFoundError(f"Fast Downward release translator missing under {translate}")
    sys.path[:0] = [str(translate), str(checkout)]

    from pddlstream.algorithms.meta import solve as pddl_solve
    from pddlstream.language.constants import PDDLProblem
    from pddlstream.language.generator import from_fn
    from pddlstream.utils import read

    def certified(kind: str):
        return from_fn(lambda *args: _one_token(kind, *args))

    pddl_dir = Path(__file__).resolve().parent / "pddl"
    stream_map = {
        "sample-grasp": certified("grasp"),
        "inverse-kinematics-pick": certified("pick_q"),
        "plan-free-motion": certified("free_path"),
        "sample-placement": certified("placement"),
        "inverse-kinematics-place": certified("place_q"),
        "plan-holding-motion": certified("holding_path"),
        "plan-open-motion": certified("open_path"),
        "plan-close-motion": certified("close_path"),
    }
    assignments = {
        "plate_0": ("right", "open_tray"),
        "bowl_0": ("left", "open_bin"),
        "mug_0": ("right", "drawer"),
    }
    init: list[tuple[object, ...]] = [
        ("arm", "left"),
        ("arm", "right"),
        ("container", "open_tray"),
        ("container", "open_bin"),
        ("container", "drawer"),
        ("hand-empty", "left"),
        ("hand-empty", "right"),
        ("accessible", "open_tray"),
        ("accessible", "open_bin"),
        ("openable", "drawer"),
        ("drawer-assigned", "drawer", "left"),
        ("closed", "drawer"),
    ]
    for object_name, (arm, container) in assignments.items():
        init.extend(
            (
                ("movable", object_name),
                ("at-surface", object_name),
                ("assigned", object_name, arm),
                ("compatible", object_name, container),
            )
        )
    goal = (
        "and",
        ("in", "plate_0", "open_tray"),
        ("in", "bowl_0", "open_bin"),
        ("in", "mug_0", "drawer"),
        ("closed", "drawer"),
    )
    problem = PDDLProblem(
        read(str(pddl_dir / "domain.pddl")),
        {},
        read(str(pddl_dir / "stream.pddl")),
        stream_map,
        init,
        goal,
    )
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="alpha_gym_pddlstream_worker_") as temp_dir:
        plan, cost, _evaluations = pddl_solve(
            problem,
            algorithm="adaptive",
            planner="lmcut-astar",
            unit_costs=True,
            max_time=float(max_time_s),
            temp_dir=temp_dir,
            verbose=False,
        )
    if plan is None:
        raise RuntimeError("PDDLStream failed to find a T08 plan")
    return {
        "actions": [
            {"name": action.name.upper(), "arguments": [str(value) for value in action.args]}
            for action in plan
        ],
        "cost": float(cost),
        "elapsed_s": time.monotonic() - started,
        "algorithm": "PDDLStream Adaptive",
        "planner": "Fast Downward A* + LM-cut",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--max-time-s", type=float, required=True)
    args = parser.parse_args()
    print(RESULT_PREFIX + json.dumps(solve(args.checkout, max_time_s=args.max_time_s)))


if __name__ == "__main__":
    main()
