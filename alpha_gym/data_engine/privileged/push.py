"""Exact BDDL front-region grounding and contact-path search on a detached Panda."""

from __future__ import annotations

from dataclasses import asdict
from itertools import product

import numpy as np

from ..harness.adapters.libero_push import requested, trajectory
from ..planning.goals import ground
from ..planning.symbolic import Operator, Problem, SearchStats, search
from ..tasks.catalog import registered
from ..tasks.upstream import definition
from .libero import _sim
from .libero_planner import _Panda
from .tabletop import down, transfer

_BOWL = "akita_black_bowl_1_main"
_PARK = "wooden_cabinet_1_top_side"

REGION = "main_table_stove_front_region"
_PAYLOADS = {"slide_plate": ("plate_1", "yellow_plate_1"), "slide_cheese": ("cream_cheese_1",)}


def binding(ref):
    expr = ground(definition(ref)["problem"])
    goal = requested(registered(ref)["instruction"])
    for name in _PAYLOADS.get(goal, ()):
        if expr == ("and", ("on", name, REGION)):
            return goal, name + "_main"
    return None


def agrees(moves, instruction):
    if len(moves) == 2:
        first = moves[0]
        if (
            requested(instruction) != "slide_plate"
            or first.get("operator") != "clear_lane"
            or first.get("object") != _BOWL
            or first.get("container") != _PARK
        ):
            return False
    elif len(moves) != 1:
        return False
    move = moves[-1]
    goal = requested(instruction)
    return (
        goal is not None
        and move.get("operator") == goal
        and move.get("object") in {n + "_main" for n in _PAYLOADS[goal]}
        and move.get("container") == REGION
    )


def _park(arm, offset, rotation, width):
    body = arm.model.body(_BOWL).id
    surface = arm.data.site_xpos[arm.model.site(_PARK).id]
    landing = surface + [0, 0, 0.024]
    grip = arm.data.xpos[body] + offset
    move = transfer(arm, body, grip, rotation, landing + offset, rotation, landing[2] + 0.122, width)
    if move:
        return dict(move, operator="clear_lane", container=_PARK, relation="on")
    return None


def _around_packet(target, stages):
    """Touch the inner rim again before the second turn, to limit slip."""
    x, y = target[:2]
    h = stages[2][1][2]
    return (
        *stages[:2],
        ("bend", np.array([x - 0.005, y - 0.170, h]), 0.030),
        ("turn", np.array([x + 0.096, y - 0.139, h]), 0.030),
        ("seat", np.array([x + 0.067, y - 0.139, h]), 0.030),
        ("slide", np.array([x + 0.097, y + 0.036, h]), 0.032),
        ("recenter", np.array([x + 0.089, y - 0.003, h - 0.002]), 0.026),
        ("align", np.array([x - 0.022, y + 0.005, h - 0.002]), 0.029),
    )


def _push(arm, goal, obj, depth, yaw_offset, *, cleared=False, entry_offset=None):
    body = arm.model.body(obj).id
    src = arm.data.xpos[body].copy()
    target = arm.data.site_xpos[arm.model.site(REGION).id].copy()
    yaw, stages = trajectory(goal, src, target, depth=depth)
    if entry_offset is not None:
        # A bowl behind the packet can block the wrist before the push even
        # starts. Refine only the entry, preserving the registered end point.
        stages = tuple(
            (name, point if name == "push" else point + entry_offset, scale) for name, point, scale in stages
        )
    if cleared:
        stages = _around_packet(target, stages)
    rotation = down(yaw + yaw_offset)
    ends = []
    for _, point, _ in stages:
        if not arm.travel(point, rotation, body, half_width=0.003):
            return None
        ends.append(len(arm.waypoints) - 1)
    return dict(
        operator=goal,
        object=obj,
        container=REGION,
        target=target.tolist(),
        track_rotation=True,
        contact_waypoints=ends,
    )


def solve(env):
    ref = f"{env.case.env_id}/{env.case.task_id}"
    match = binding(ref)
    if not match:
        return [], {"reason": "not_a_stove_front_goal"}
    sim = _sim(env)
    arm = _Panda(sim)
    start = arm.data.qpos[arm.q].copy()
    goal, obj = match
    free = frozenset({("free", "panda")})
    lane = frozenset({("completed", "lane")})
    pending = frozenset({("pending", "lane")})
    desired = frozenset({("placed", "payload", "apron")})
    # An object between the plate and the burner obstructs the direct path.
    # Its grasp must be planned on the same detached model as the final push.
    blocked = False
    if goal == "slide_plate" and _BOWL in arm.names:
        reference = arm.data.xpos[arm.model.body(obj).id]
        relative = arm.data.xpos[arm.model.body(_BOWL).id] - reference
        blocked = 0 < relative[0] < 0.15 and 0 < relative[1] < 0.18
    program = [Operator(goal, free | lane, desired, lane)]
    if blocked:
        program.append(Operator("clear_lane", free | pending, lane, pending))
    problem = Problem(
        {"panda": "actuator", "payload": "item", "apron": "slot", "lane": "stage"},
        free | (pending if blocked else lane),
        desired,
        tuple(program),
    )
    stats = SearchStats()

    def refine(operator, prefix):
        if operator.name == "clear_lane":
            from .counter import _grasps

            body = arm.model.body(_BOWL).id
            for grip in _grasps(arm, body, "counter bowl"):
                trial = _Panda(sim)
                if clearing := _park(trial, *grip):
                    yield trial.motion(clearing, start), trial.data.qpos.copy(), trial.checked
            return
        entries: tuple[tuple[float, float, float] | None, ...]
        if goal == "slide_cheese":
            entries = ((0.014, 0.019, 0.0), (0.029, 0.024, 0.0), (0.016, 0.031, 0.0), None)
        else:
            entries = (None,)
        for entry in entries:
            for yaw, depth in product((0.0, 0.25, -0.25, -0.38, 1.57), (0.0, 0.002, -0.001)):
                trial = _Panda(sim)
                if prefix:
                    trial.data.qpos[:] = prefix[-1][1]
                    trial.mj.mj_fwdPosition(trial.model, trial.data)
                q0 = trial.data.qpos[trial.q].copy()
                if move := _push(trial, goal, obj, depth, yaw, cleared=bool(prefix), entry_offset=entry):
                    witness = trial.motion(move, q0)
                    witness["grasp"] = "nonprehensile"
                    yield witness, trial.data.qpos.copy(), trial.checked

    plans = []
    for ops, choices in search(problem, refine, stats=stats):
        moves = [item[0] for item in choices]
        plans.append(
            dict(
                moves=moves,
                operators=ops,
                cost=sum(m["joint_length_rad"] for m in moves),
                initial_joints={"primary": start.tolist()},
                samples=sum(item[2] for item in choices),
                collision_scope="sampled_arm_against_static_scene",
                dynamics_verified=False,
                pending=["clearance", "sliding_contact", "payload_path", "native_goal"],
            )
        )
    return plans, dict(**problem.pddl(), search=asdict(stats))
