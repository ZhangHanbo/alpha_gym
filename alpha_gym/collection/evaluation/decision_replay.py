"""Re-evaluate conditional branches using only the public trace and registered tools."""

from __future__ import annotations

from ..datasets import load_depth
from ..datasets.turns import aligned
from ..datasets.verify import frame_data, require
from ..execution.public import Context
from ..harness.adapters import franka_vision, libero_vision
from ..harness.adapters.franka import Franka
from ..harness.contracts import EpisodeEnd
from ..planning.conditional import ConditionalProgram, decode, largest, select
from ..util import digest, read, rows


def _estimate(public, step, observation, goal, arguments):
    name = "base_0_rgb" if goal == "placed" else "agentview"
    calibration = next(x for x in rows(public / "calibration.jsonl") if x["step"] == step)
    data = load_depth(public, calibration["artifact"], step)
    with frame_data(public, observation["frame"]) as rgb:
        camera = {key.split("/")[1]: data[key] for key in data if key.startswith(name + "/")}
        camera["rgb"] = rgb[name]
        if goal == "placed":
            return franka_vision.locate(camera, "robot_rgbd")
        return libero_vision.locate(camera, arguments["query"])


def _perception(public, observations, goal):
    """Include hidden skill leaves in the audit without promoting them to agent labels."""
    from types import SimpleNamespace

    receipts = {r["call_id"]: r["result"] for r in rows(public / "receipts.jsonl")}
    parents = {}
    for event in rows(public / "calls.jsonl"):
        ref = event["call_id"]
        if event["tool"] == "check_placement":
            parents[ref] = event["arguments"]
        if event["tool"] != "locate":
            continue
        step = event["start_step"]
        args = event["arguments"]
        require(not args.get("use_segment"), "Unexpected segmentation provider in paired run")
        estimate = _estimate(public, step, observations[step], goal, args)
        require(digest(estimate) == digest(receipts[ref]), "Visual evidence could not be reproduced")
        parent = event["parent_call_id"]
        if parent in parents:
            robot = Franka(SimpleNamespace(call=lambda _name, value=estimate: value))
            check = robot.check_placement(**parents.pop(parent))
            require(digest(check) == digest(receipts[parent]), "Staged block differs from visual evidence")
    require(not parents, "Placement without visual evidence")


def replay(public, env):
    """Match every agent request to its exact arguments. Recompute the routing evidence from pixels."""
    program = decode(read(public / "program.json"))
    observations = list(rows(public / "observations.jsonl"))
    _perception(public, observations, program.goal)
    turns = list(aligned(public))
    cursor = 0
    evidence = {}

    def call(name, **args):
        nonlocal cursor, evidence
        require(cursor < len(turns), "Missing agent turn")
        turn, seq = turns[cursor]
        require(
            len(seq) == len(turn["calls"]) == 1
            and digest(seq[0]["action"]) == digest(dict(tool=name, arguments=args)),
            "Action differs from public program",
        )
        result = seq[0]["receipt"]
        if name == "locate" and cursor == 0:
            evidence = result
        cursor += 1
        ctx.obs = observations[turn["end_step"]]
        if result.get("reason") == "episode_boundary":
            raise EpisodeEnd
        return result

    class Reader(Context):
        def call(self, name, **args):
            return call(name, **args)

    def reject(_):
        raise ValueError("Offline audit cannot dispatch simulator commands")

    ctx = Reader(
        reject, observations[0], env_id=env, profile="robot_rgbd", models={}, horizon=len(observations) - 1
    )
    try:
        ctx.run(program)
    except EpisodeEnd:
        pass
    require(cursor == len(turns), "Unexpected trailing agent turn")
    if not isinstance(program, ConditionalProgram):
        return None
    selected = select(program.goal, program.selector, evidence)
    # No credit for an implicit choice inside a composite or an unexecuted plan.
    route, point = None, None
    if selected and len(turns) > 1:
        first = turns[1][1][0]["action"]
        if program.goal == "placed" and first["tool"] == "plan_motion":
            route = {"left": "direct", "right": "relay"}[first["arguments"]["arm"]]
            point = largest(evidence)["xy"]
        if program.goal == "inside":
            route = {"open": "open", "carry": "insert"}.get(first["tool"])
            point = evidence.get("position")
        require(route == selected, "Selected route differs from the first executed decision")
    return dict(
        route=route,
        observed=select(program.goal, "observed", evidence),
        evidence=digest(evidence),
        reference_m=point,
    )
