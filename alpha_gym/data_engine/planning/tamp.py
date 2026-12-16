"""Teacher-side task and motion hypotheses. No geometry enters a public Program."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from ..util import encode
from .regression import public_goal


def _constraints(env, world, goal):
    if env.case.env_id == "behavior_1k":
        from ..privileged.radio import routes

        return routes(world)
    if env.case.env_id == "dual_franka":
        from ..privileged.franka import candidates

        return candidates(env)[:3]
    if env.case.env_id.startswith("libero"):
        from ..privileged.libero_planner import candidates as libero

        return libero(env)[:3]
    from ..privileged.mobile import candidates as mobile

    return mobile(env, world, goal)[:3]


def plan(env, obs, world):
    goal = public_goal(obs["instruction"], env.case.env_id)
    alternatives = _constraints(env, world, goal)
    data = dict(goal=goal, alternatives=alternatives, solver="geometric_candidates", verified=False)
    root = os.environ.get("ALPHA_GYM_PDDLSTREAM_ROOT")
    if root and alternatives and env.case.env_id != "behavior_1k":
        import json

        result = subprocess.run(
            [sys.executable, "-m", "alpha_gym.data_engine.planning.stream", str(Path(root).resolve())],
            input=encode(alternatives),
            text=True,
            capture_output=True,
            timeout=60,
        )
        if result.returncode:
            raise RuntimeError(f"PDDLStream solver failed: {result.stderr[-650:]}")
        data.update(json.loads(result.stdout.strip().splitlines()[-1]))
    if alternatives:
        data["selected"] = data.get("selected", 0)
        data["refinement"] = refinements(data, obs["instruction"])
    return data


def refinements(teacher, instruction):
    """Compile witness operations to necessary effects. Do not copy object IDs or poses.

    Auxiliary clearing and relay motions belong to that witness alone. The public
    planner may find a different grasp or a different obstacle-free path.
    """
    from ..harness.adapters.franka import carry_arguments

    goals = {
        "transfer": "placed",
        "carry": "placed",
        "push": "closed",
        "open": "opened",
        "press": "activated",
    }
    witnesses = teacher["alternatives"]
    order = [teacher["selected"], *(i for i in range(len(witnesses)) if i != teacher["selected"])]
    routes = []
    for index in order:
        moves = witnesses[index]["moves"]
        clauses = [m["clause"] for m in moves if "clause" in m and not m.get("relay")]
        ops = [m.get("operator", "transfer") for m in moves]
        if not ops or goals.get(ops[-1]) != teacher["goal"]:
            continue
        if clauses:
            expected = carry_arguments(instruction).get("clauses", [])
            if clauses != [n for n, c in enumerate(expected) for _ in range(3 if c["count"] == "all" else 1)]:
                continue
        routes.append(
            dict(
                witness=index,
                effect=goals[ops[-1]],
                ordered_clauses=clauses,
                dependencies=[[k, k + 1] for k in range(len(moves) - 1)],
                operators=ops,
            )
        )
    return routes


def normal_choices(teacher, profile, specs, models):
    from .regression import programs

    seen = set()
    for route in teacher["refinement"]:
        for program in programs(route["effect"], profile, specs, models):
            if program not in seen:
                seen.add(program)
                yield program
