"""Plan nesting before serving. The second grasp must bridge the two bowl walls."""

from __future__ import annotations

from dataclasses import asdict
from itertools import product
from typing import NamedTuple

import numpy as np

from ..harness.adapters.libero_stack import requested
from ..planning.goals import ground
from ..planning.symbolic import Operator, Problem, SearchStats, search
from ..tasks.catalog import registered
from ..tasks.upstream import definition
from .libero import _sim
from .libero_planner import _Panda
from .tabletop import down, predict_settling, transfer

TRAY = "wooden_tray_1_contain_region"


class Bowls(NamedTuple):
    upper: str
    lower: str

    def motions(self):
        return (
            dict(operator="nest", object=self.upper + "_main", relation="on", container=self.lower),
            dict(
                operator="serve_stack",
                object=self.lower + "_main",
                companion=self.upper + "_main",
                relation="inside",
                container=TRAY,
            ),
        )


def _order(instruction):
    order = requested(instruction)
    names = {"left serving bowl": "akita_black_bowl_1", "right serving bowl": "akita_black_bowl_2"}
    return Bowls(*(names[q] for q in order)) if order else None


def binding(ref):
    bowls = _order(registered(ref)["instruction"])
    if not bowls:
        return None
    problem = definition(ref)["problem"]
    goal = ground(problem)
    expected = (("on", bowls.upper, bowls.lower), ("in", bowls.lower, TRAY))
    if goal[0] != "and" or sorted(goal[1:]) != sorted(expected):
        return None
    for i, side in enumerate(("left", "right"), 1):
        if [
            "On",
            f"akita_black_bowl_{i}",
            f"living_room_table_akita_black_bowl_{side}_init_region",
        ] not in problem["initial"]:
            return None
    return bowls


def agrees(moves, instruction):
    bowls = _order(instruction)
    return bool(
        bowls
        and len(moves) == 2
        and "companion" not in moves[0]
        and all(
            all(move.get(k) == v for k, v in expected.items())
            for move, expected in zip(moves, bowls.motions(), strict=True)
        )
    )


def _problem():
    free = ("free", "panda")
    ready = frozenset({("available", "upper"), ("available", "lower")})
    nest = ("completed", "nested")
    tray = ("placed", "lower", "tray")
    return Problem(
        dict(panda="actuator", upper="item", lower="item", nested="stage", tray="slot"),
        ready | {free, ("vacant", "tray")},
        frozenset({nest, tray}),
        (
            Operator("nest", ready | {free}, frozenset({nest}), ready),
            Operator(
                "serve_stack",
                frozenset({free, nest, ("vacant", "tray")}),
                frozenset({tray}),
                frozenset({("vacant", "tray")}),
            ),
        ),
    )


def _resting(arm, top, base):
    # The planning copy needs real support contact before the second pinch.
    predict_settling(arm)
    d, m = arm.data, arm.model
    delta = d.xpos[top] - d.xpos[base]
    return bool(
        0.010 < delta[2] < 0.045
        and np.linalg.norm(delta[:2]) < 0.022
        and any(set(m.geom_bodyid[[c.geom1, c.geom2]]) == {top, base} for c in d.contact[: d.ncon])
    )


def solve(env):
    bowls = binding(f"{env.case.env_id}/{env.case.task_id}")
    if not bowls:
        return [], {"reason": "inconsistent_bowl_order"}
    sim = _sim(env)
    initial = _Panda(sim)
    top, base = (initial.model.body(name + "_main").id for name in bowls)
    start = initial.data.qpos[initial.q].copy()
    problem = _problem()
    stats = SearchStats()

    def refine(op, prefix):
        second = op.name == "serve_stack"
        # Try the rim away from the tray first. The gripper housing can
        # otherwise intersect the tray when the bowls start close to it.
        options = (
            product(
                (0.034, 0.037, 0.040, 0.031),
                (-0.045, 0.045, -0.043, 0.043, -0.048, 0.048, -0.041, 0.041),
                (0.004, 0.002, 0.001),
            )
            if second
            else product((0.030, 0.033, 0.026), (0.047, 0.045), (0.0018,))
        )
        # The native OSC accepts a binary gripper command. Several feasible
        # widths at one pinch point produce the same rollout. Keep the first
        # valid width and spend the remaining trials on distinct rim poses.
        admitted = set()
        for height, lateral, gap in options:
            if (height, lateral) in admitted:
                continue
            arm = _Panda(sim)
            if prefix:
                arm.data.qpos[:] = prefix[-1][1]
                arm.mj.mj_fwdPosition(arm.model, arm.data)
            q0 = arm.data.qpos[arm.q].copy()
            offset = np.array([0.0, lateral, height])
            if second:
                link = (base, top)
                grip = arm.data.xpos[base] + offset
                landing = arm.data.site_xpos[arm.model.site(TRAY).id] + offset + [0, 0, 0.040]
            else:
                link = top
                grip = arm.data.xpos[top] + offset
                landing = arm.data.xpos[base] + offset + [0, 0, 0.054]
            cruise = max(grip[2] + 0.150, landing[2] + 0.065)
            move = transfer(arm, link, grip, down(0), landing, down(0), cruise, gap)
            if move is None or (not second and not _resting(arm, top, base)):
                continue
            admitted.add((height, lateral))
            move.update(bowls.motions()[int(second)])
            yield arm.motion(move, q0), arm.data.qpos.copy(), arm.checked

    plans = []
    for ops, choices in search(problem, refine, stats=stats):
        moves = [item[0] for item in choices]
        plans.append(
            dict(
                moves=moves,
                operators=ops,
                cost=sum(m["joint_length_rad"] for m in moves),
                initial_joints={"primary": start.tolist()},
                samples=sum(v[2] for v in choices),
                collision_scope="sampled_mujoco_scene_and_nested_pair",
                dynamics_verified=False,
                pending=["coupled_grasp_retention", "native_goal"],
            )
        )
    return plans, dict(**problem.pddl(), search=asdict(stats))
