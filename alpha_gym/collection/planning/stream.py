"""Isolated PDDLStream solver over bounded continuous candidate paths."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

DOMAIN = """(define (domain transfers)
 (:requirements :strips)
 (:predicates (move ?m) (arc ?s ?e ?m) (motion ?m ?p) (at ?s))
 (:action advance :parameters (?s ?e ?m ?p)
  :precondition (and (at ?s) (arc ?s ?e ?m) (motion ?m ?p))
  :effect (and (not (at ?s)) (at ?e))))"""
STREAM = """(define (stream transfers)
 (:stream ground :inputs (?m) :domain (move ?m)
  :outputs (?p) :certified (motion ?m ?p)))"""


def solve(root, alternatives):
    sys.path[:0] = [str(root / "downward/builds/release/bin/translate"), str(root)]
    from pddlstream.algorithms.meta import solve as solve_pddl
    from pddlstream.language.constants import PDDLProblem
    from pddlstream.language.generator import from_fn

    init: list[tuple[str, ...]] = [("at", "s")]
    moves = {}
    for i, candidate in enumerate(alternatives):
        previous = "s"
        for j, move in enumerate(candidate["moves"]):
            key = f"m{i}_{j}"
            end = "g" if j == len(candidate["moves"]) - 1 else f"n{i}_{j}"
            init.extend([("arc", previous, end, key), ("move", key)])
            previous = end
            moves[key] = move

    def sample(key):
        move = moves[key]
        # Only certify actual IK witnesses returned by the simulator-specific planner.
        joints = np.asarray(move["joint_waypoints"], float)
        if joints.ndim != 2 or not len(joints) or not np.isfinite(joints).all():
            return None
        return (tuple(map(tuple, joints)),)

    problem = PDDLProblem(DOMAIN, {}, STREAM, {"ground": from_fn(sample)}, init, ("at", "g"))
    with tempfile.TemporaryDirectory() as tmp:
        steps, cost, _ = solve_pddl(
            problem,
            algorithm="adaptive",
            planner="lmcut-astar",
            unit_costs=True,
            temp_dir=tmp,
            max_time=30,
            verbose=False,
        )
    if not steps:
        raise RuntimeError("No grounded task plan")
    return dict(
        solver="pddlstream",
        cost=cost,
        selected=int(steps[0].args[2][1:].split("_")[0]),
        steps=[
            dict(
                operator=moves[a.args[2]].get("operator", "transfer"),
                arm=moves[a.args[2]]["arm"],
                waypoint_count=len(a.args[3]),
            )
            for a in steps
        ],
    )


if __name__ == "__main__":
    import os

    # Fast Downward also uses a relative temp/ even when temp_dir is specified.
    with tempfile.TemporaryDirectory() as work:
        os.chdir(work)
        print(json.dumps(solve(Path(sys.argv[1]), json.load(sys.stdin))))
