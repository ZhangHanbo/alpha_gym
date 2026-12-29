"""Ground the requested book and shelf level, including an ungrasped final slide."""

from __future__ import annotations

from dataclasses import asdict
from itertools import product

import numpy as np

from ..harness.adapters.libero_shelf import requested
from ..planning.goals import ground
from ..planning.symbolic import Operator, Problem, SearchStats, search
from ..tasks.catalog import registered
from ..tasks.language import runtime_ref
from ..tasks.upstream import definition
from .libero import _sim
from .libero_planner import _ServoArm
from .tabletop import down, predict_settling, transfer

BOOKS = {
    "black book": "black_book_1",
    "left yellow book": "yellow_book_2",
    "right yellow book": "yellow_book_1",
}
TOP = "wooden_two_layer_shelf_1_top_side"
REGIONS = {
    "shelf_top": TOP,
    "shelf_insert": "wooden_two_layer_shelf_1_top_region",
    "shelf_slide": "wooden_two_layer_shelf_1_bottom_region",
}


def _clause(intent):
    return ("on" if intent.goal == "shelf_top" else "in", BOOKS[intent.book], REGIONS[intent.goal])


def binding(ref):
    intent = requested(registered(ref)["instruction"])
    if intent and ground(definition(ref)["problem"]) == ("and", _clause(intent)):
        return intent
    return None


def identities(intent):
    predicate, obj, site = _clause(intent)
    if intent.goal == "shelf_slide":
        yield dict(operator="lay_flat", object=obj + "_main", relation="on", container="study_table")
    yield dict(
        operator="slide_book" if intent.goal == "shelf_slide" else "carry",
        object=obj + "_main",
        relation="inside" if predicate == "in" else "on",
        container=site,
    )


def agrees(moves, instruction, goal):
    intent = requested(instruction)
    if not intent or intent.goal != goal:
        return False
    expected = list(identities(intent))
    return len(moves) == len(expected) and all(
        move.get(k) == value for move, spec in zip(moves, expected) for k, value in spec.items()
    )


def _placement(arm, intent, variant):
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    height, offset, pitch, dz = variant
    m, d = arm.model, arm.data
    body = m.body(BOOKS[intent.book] + "_main").id
    (surface,) = np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))
    axis = d.geom_xmat[surface].reshape(3, 3)[:, 0]
    yaw = (np.arctan2(-axis[0], axis[1]) + np.pi / 2) % np.pi - np.pi / 2
    source = d.geom_xpos[surface] + [0, 0, height]
    width = float(m.geom_aabb[surface, 3] - 0.002)
    top = d.site_xpos[m.site(TOP).id].copy()
    target = d.site_xpos[m.site(REGIONS[intent.goal]).id].copy()
    entry = None
    cruise = top[2] + 0.12
    if intent.goal == "shelf_top":
        target += [offset, 0, float(m.geom_aabb[surface, 5]) + height + 0.021 + dz]
        cruise += 0.055
        via = np.r_[(source[:2] + target[:2]) * 0.5, cruise]
    else:
        if intent.goal == "shelf_slide":
            target += [offset, -0.204, 0.075 + dz]
            entry = target + [0, -0.097, 0.028]
        else:
            target += [offset, -0.128, 0.016 + dz]
            entry = target + [0, -0.110, 0]
        via = np.r_[entry[:2], cruise]
    orient = Rotation.from_euler("x", pitch).as_matrix() @ down(0)
    move = transfer(arm, body, source, down(yaw), target, orient, cruise, width, via=via, entry=entry)
    if move and intent.goal == "shelf_slide":
        predict_settling(arm)
        if abs(d.geom_xmat[surface].reshape(3, 3)[2, 0]) < 0.96:
            return None
    return move


def _slide(arm, intent, height):
    """Estimate the trailing edge after release and push from outside the lip."""
    d, m = arm.data, arm.model
    body = m.body(BOOKS[intent.book] + "_main").id
    (surface,) = np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))
    extents = np.abs(d.geom_xmat[surface].reshape(3, 3)) @ m.geom_aabb[surface, 3:]
    center = d.geom_xpos[surface].copy()
    address = m.jnt_qposadr[m.body_jntadr[body]] + 1
    start = d.qpos[address]
    slot = d.site_xpos[m.site(REGIONS[intent.goal]).id].copy()
    touch = center[1] - extents[1] - 0.013
    behind = np.array([center[0], touch - 0.040, center[2] + height])
    end = np.array([center[0], slot[1] - 0.194, behind[2]])
    if not behind[1] < touch < end[1]:
        return None
    for point in (arm.point, behind):
        if not arm.travel(point, down(0), body, half_width=0.002):
            return None

    def contact(qpos, point):
        qpos[address] = start + max(0.0, point[1] - touch)

    if not arm.travel(end, down(0), body, half_width=0.002, attachment=contact):
        return None
    return dict(target=end.tolist(), track_rotation=True, contact_y_m=float(touch))


def _problem(intent):
    objects = dict(book="item", shelf="slot", panda="actuator")
    initial = frozenset({("free", "panda"), ("available", "book"), ("vacant", "shelf")})
    goal = frozenset({("placed", "book", "shelf")})
    ops: tuple[Operator, ...]
    if intent.goal == "shelf_slide":
        objects["table"] = "surface"
        ready = frozenset({("on", "book", "table")})
        ops = (
            Operator("lay_flat", initial, ready, frozenset({("available", "book")})),
            Operator(
                "slide_book", ready | (initial - {("available", "book")}), goal, ready | {("vacant", "shelf")}
            ),
        )
    else:
        ops = (Operator("carry", initial, goal, initial - {("free", "panda")}),)
    return Problem(objects, initial, goal, ops)


def _samples(intent):
    if intent.goal == "shelf_top":
        return product((0.034, 0.039, 0.028), (0.0, -0.034), (0.0,), (0.0, 0.012))
    if intent.book == "black book":
        # A low pinch bottoms the taller cover against the palm. Offset
        # the descent to clear the standing book beside the opening.
        return product((0.043, 0.046, 0.040), (-0.094, -0.099), (1.16, 1.25, 1.07), (0.0, 0.008, -0.007))
    side = (-0.086, -0.067) if intent.goal == "shelf_slide" else (-0.055, -0.084)
    return product((0.034, 0.027, 0.039), side, (1.16, 1.25, 1.07), (0.0, -0.007, 0.008))


def solve(env):
    intent = binding(runtime_ref(env))
    if not intent:
        return [], {"reason": "not_a_bookshelf_goal"}
    sim = _sim(env)
    initial = _ServoArm(sim)
    start = initial.data.qpos[initial.q].copy()
    steps = {move["operator"]: move for move in identities(intent)}
    problem = _problem(intent)
    stats = SearchStats()

    def refine(op, prefix):
        sliding = op.name == "slide_book"
        for variant in (0.004, 0.008, 0.0) if sliding else _samples(intent):
            arm = _ServoArm(sim)
            if prefix:
                arm.data.qpos[:] = prefix[-1][1]
                arm.mj.mj_fwdPosition(arm.model, arm.data)
            q0 = arm.data.qpos[arm.q].copy()
            move = _slide(arm, intent, variant) if sliding else _placement(arm, intent, variant)
            if move:
                motion = arm.motion({**move, **steps[op.name], "servo_waypoints": arm.endpoints}, q0)
                if sliding:
                    motion["grasp"] = "nonprehensile"
                yield motion, arm.data.qpos.copy(), arm.checked

    plans = []
    for ops, choices in search(problem, refine, stats=stats):
        moves = [x[0] for x in choices]
        plans.append(
            dict(
                moves=moves,
                operators=ops,
                cost=sum(m["joint_length_rad"] for m in moves),
                initial_joints={"primary": start.tolist()},
                samples=sum(x[2] for x in choices),
                collision_scope="sampled_arm_and_book",
                dynamics_verified=False,
                pending=["grasp_retention", "shelf_contact", "native_goal"],
            )
        )
    return plans, dict(**problem.pddl(), search=asdict(stats))
