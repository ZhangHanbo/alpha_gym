"""Ground cabinet conjunctions with drawer travel and attached-object IK on detached MuJoCo data."""

from __future__ import annotations

from dataclasses import asdict
from itertools import product
from typing import NamedTuple

import numpy as np

from ..harness.adapters.libero_drawers import Intent, requested
from ..planning.bddl_bindings import DishTask
from ..planning.goals import ground
from ..planning.symbolic import Fact, Operator, Problem, SearchStats, search
from ..tasks.catalog import registered
from ..tasks.upstream import definition
from .counter import _grasps
from .libero import _sim
from .libero_planner import _dish, _drawer, _drawer_samples, _Panda, _ServoArm
from .tabletop import down, predict_settling, transfer

_PAYLOADS = {
    "drawer bowl": ("akita_black_bowl_1", "black_bowl_1"),
    "drawer pudding": ("chocolate_pudding_1",),
    "front butter": ("butter_1",),
    "rear butter": ("butter_2",),
    "drawer wine": ("wine_bottle_1",),
    "drawer ketchup": ("ketchup_1",),
    "drawer cheese": ("cream_cheese_1",),
}
_OPS = {
    "drawer_close": ("shut",),
    "drawer_store": ("insert",),
    "drawer_tip": ("insert",),
    "drawer_store_close": ("insert", "shut"),
    "drawer_tip_close": ("insert", "shut"),
    "drawer_open_store": ("open", "insert"),
    "drawer_close_top": ("shut", "top_place"),
    "drawer_change": ("shut", "open"),
}


class Binding(NamedTuple):
    intent: Intent
    cabinet: str
    payload: str

    @property
    def drawer(self):
        return self.cabinet + "_" + self.intent.level + "_region"

    @property
    def surface(self):
        return self.cabinet + "_top_side"

    def clauses(self):
        for op in _OPS[self.intent.goal]:
            if op == "shut":
                yield ("close", self.drawer)
            elif op == "open":
                # Some Pro language variants require an opening as an
                # access precondition only, without scoring it separately.
                if self.intent.item != "drawer cheese":
                    yield ("open", self.cabinet + "_top_region")
            elif op == "insert":
                yield ("in", self.payload, self.drawer)
            else:
                yield ("on", self.payload, self.surface)


def _candidates(instruction):
    intent = requested(instruction)
    if intent:
        for cabinet, payload in product(
            ("wooden_cabinet_1", "white_cabinet_1"), _PAYLOADS.get(intent.item, ("",))
        ):
            yield Binding(intent, cabinet, payload)


def binding(ref):
    expr = ground(definition(ref)["problem"])
    if not expr or expr[0] != "and":
        return None
    for target in _candidates(registered(ref)["instruction"]):
        if sorted(expr[1:]) == sorted(target.clauses()):
            return target
    return None


def _identity(goal, op):
    if op == "shut":
        return dict(operator=op, object=goal.cabinet + "_cabinet_" + goal.intent.level)
    if op == "open":
        return dict(operator=op, object=goal.cabinet + "_cabinet_top")
    return dict(
        operator=op,
        object=goal.payload + "_main",
        container=goal.drawer if op == "insert" else goal.surface,
        relation="inside" if op == "insert" else "on",
    )


def agrees(moves, instruction, effect):
    for goal in _candidates(instruction):
        if effect != goal.intent.goal:
            continue
        operations = _OPS[goal.intent.goal]
        expected = moves
        if (
            goal.intent.level == "bottom"
            and goal.intent.item in ("", "drawer wine")
            and moves
            and moves[0].get("operator") == "clear_access"
            and moves[0].get("object") == "akita_black_bowl_1_main"
            and moves[0].get("container") == "worktop"
            and moves[0].get("relation") == "on"
        ):
            expected = moves[1:]
        if len(expected) == len(operations) and all(
            move.get(key) == value
            for op, move in zip(operations, expected, strict=True)
            for key, value in _identity(goal, op).items()
        ):
            return True
    return False


def _problem(target, *, obstruction=False):
    level = target.intent.level
    ops = _OPS[target.intent.goal]
    objects = {"panda": "actuator", level: "drawer", "top": "drawer"}
    free = ("free", "panda")
    start: set[Fact] = {free}
    goals: set[Fact] = set()
    effect: Fact
    order = []
    if target.payload:
        objects["payload"] = "item"
        start.add(("available", "payload"))
    if "open" in ops:
        start.add(("closed", "top"))
    if ops[0] != "open":
        start.add(("opened", level))
    if obstruction:
        objects["bowl"] = "item"
        # Only the central lane is occupied. A collision-free lateral
        # push may still be feasible, so clearing the lane is optional.
        obstructed = ("blocked", level, "bowl")
        start.add(obstructed)
        before_transfer = {("available", "payload")} if target.payload else set()
        order.append(
            Operator(
                "clear_access",
                frozenset({free, obstructed, ("opened", level)} | before_transfer),
                frozenset({("clear", level)}),
                frozenset({obstructed}),
                cost=1.25,
            )
        )
    for op in ops:
        pre: set[Fact] = {free}
        if op == "open":
            if level == "bottom":
                pre.add(("closed", level))
            effect = ("opened", "top")
            remove = ("closed", "top")
        elif op == "shut":
            if "insert" in ops:
                pre.add(("inside", "payload", level))
            effect = ("closed", level)
            remove = ("opened", level)
        else:
            remove = ("available", "payload")
            if op == "insert":
                pre.add(("opened", level))
                effect = ("inside", "payload", level)
            else:
                objects["surface"] = "surface"
                pre.add(("closed", level))
                effect = ("on", "payload", "surface")
        goals.add(effect)
        order.append(Operator(op, frozenset(pre | {remove}), frozenset({effect}), frozenset({remove})))
    return Problem(objects, frozenset(start), frozenset(goals), tuple(order))


def _handle(arm, goal):
    model, data = arm.model, arm.data
    level = goal.intent.level
    joint = model.joint(f"{goal.cabinet}_{level}_level")
    body = model.jnt_bodyid[joint.id]
    axis = data.xaxis[joint.id].copy()
    boxes = np.flatnonzero((model.geom_bodyid == body) & (model.geom_contype != 0))
    point = data.geom_xpos[boxes[np.argmin(data.geom_xpos[boxes] @ axis)]].copy()
    return body, joint, axis, point


def _push(arm, goal, variant):
    from scipy.spatial.transform import Rotation as R  # type: ignore[import-untyped]

    body, joint, axis, handle = _handle(arm, goal)
    travel = joint.qposadr[0]
    origin = float(arm.data.qpos[travel])
    if origin >= 0 or abs(axis[1]) < 0.96:
        return None
    x, tilt, z, yaw, lead = variant
    rotation = R.from_euler("x", tilt * axis[1]).as_matrix() @ down(yaw)
    low = goal.intent.level == "bottom"
    aligned = handle + [x, 0, z]
    entry = aligned - axis * (0.044 if low else 0.085)
    target = aligned + axis * (-origin + lead)
    payload = None
    if "insert" in _OPS[goal.intent.goal]:
        obj = arm.model.body(goal.payload + "_main").id
        address = arm.model.jnt_qposadr[arm.model.body_jntadr[obj]]
        payload = slice(address, address + 3)
        start = arm.data.qpos[payload].copy()

    # Approximate a prismatic contact after the front pads reach the handle.
    # The carcass is a hard stop at zero even though the MJCF range allows
    # positive travel. A carried item moves with the tray in this hypothesis.
    def slide(qpos, point):
        translation = max(0.0, (point - aligned) @ axis + 0.016)
        qpos[travel] = min(0.0, origin + translation)
        if payload is not None:
            qpos[payload] = start + axis * (qpos[travel] - origin)

    ends = []
    for point in (entry + [0, 0, 0.156], entry, target):
        if not arm.travel(
            point, rotation, body, half_width=0.003, attachment=slide if point is target else None
        ):
            return None
        ends.append(len(arm.waypoints) - 1)
    if goal.intent.goal in ("drawer_close_top", "drawer_change"):
        if not arm.travel(entry + [0, 0, 0.110], rotation, body, half_width=0.003):
            return None
    return dict(
        **_identity(goal, "shut"),
        source=handle.tolist(),
        target=target.tolist(),
        axis=axis.tolist(),
        slide_m=-origin,
        track_rotation=True,
        contact_waypoints=ends,
    )


def _variants(arm, goal, op):
    if op == "clear_access":
        yield from _grasps(arm, arm.model.body("akita_black_bowl_1_main").id, "counter bowl")
    elif op == "open":
        if goal.intent.goal == "drawer_change":
            yield from ((-0.55, 0.46, 0.36), (-0.55, 0.40, 0.32), (-0.35, 0.46, 0.38))
            yield from product((-0.55, 0.0, 0.55), (0.54, 0.40, 0.67), (-0.48, 0.0, 0.48))
        yield from _drawer_samples()
    elif op == "shut":
        low = goal.intent.level == "bottom"
        shifts = (-0.049, 0.0, 0.042) if low and not goal.payload else (0.0, -0.035, 0.035)
        if goal.intent.item == "drawer wine":
            for x, tilt in product((0.0, -0.039, -0.012, 0.033), (0.74, 0.66, 0.85)):
                yield x, tilt, 0.012, 1.14, 0.006
        if low and not goal.payload:
            # A nearly axial reach keeps the wrist clear of the wine rack.
            for yaw, tilt in product((1.14, 1.36, 1.56), (0.76, 0.66)):
                yield 0.0, tilt, 0.012, yaw, 0.006
        for x, lead, offset in product(shifts, (-0.003, 0.006), (0.0, -0.14, 0.12)):
            yield x, (0.78 if low else 1.02) + offset, 0.011 if low else 0.0, np.pi / 2 if low else 0.0, lead
        if low:
            for x, tilt, yaw in product((0.075, -0.073, 0.056), (0.57, 0.82, 0.97), (np.pi / 2, 0.0, -0.45)):
                yield x, tilt, 0.023, yaw, 0.011
            for x, tilt in product((0.047, -0.059, 0.0), (0.45, 0.57, 0.71, 0.86)):
                yield x, tilt, 0.005, 0.0, -0.003
    else:
        item = goal.intent.item
        body = arm.model.body(goal.payload + "_main").id
        if item == "drawer bowl" and goal.intent.goal == "drawer_open_store":
            yield from product((0.0, -0.48, 0.48, -0.92, 0.92, -np.pi / 2), (0.32, 0.44, 0.57, 0.17, 0.0))
        elif item == "drawer wine" and goal.intent.goal == "drawer_tip_close":
            # Grip across the neck to leave the bottle free to pitch as
            # the fingers open. Other wrist yaws can strike the cabinet.
            for height in (0.129, 0.136, 0.133, 0.139):
                yield np.array([0.0, 0.0, height]), down(np.pi / 2), 0.004
        elif item in ("drawer bowl", "drawer cheese", "drawer wine"):
            name = {
                "drawer bowl": "counter bowl",
                "drawer wine": "wine bottle",
                "drawer cheese": "cheese packet",
            }[item]
            yield from _grasps(arm, body, name)
            if item == "drawer wine":
                for h, yaw in product((0.129, 0.136, 0.118), (0.38, -0.38, np.pi / 2, -np.pi / 2)):
                    yield np.array([0.0, 0.0, h]), down(yaw), 0.004
        elif item == "drawer pudding":
            for z, tilt in product((0.008, 0.012, 0.016, 0.004), (0.0, -0.14, -0.26)):
                from scipy.spatial.transform import Rotation as R

                yield np.array([0.0, 0.0, z]), R.from_euler("x", tilt).as_matrix() @ down(0.0), 0.020
        elif item == "drawer ketchup":
            for h, yaw in product((0.053, 0.046, 0.06), (np.pi / 2, 0.0, -np.pi / 2)):
                yield np.array([0.0, 0.0, h]), down(yaw), 0.008
        else:
            for h, yaw in product((0.004, 0.012, 0.019), (0.0, np.pi / 2, -np.pi / 2)):
                yield np.array([0.0, 0.0, h]), down(yaw), 0.017


def _clear_access(arm, goal, variant):
    body = arm.model.body("akita_black_bowl_1_main").id
    offset, hand, width = variant
    _, _, axis, handle = _handle(arm, goal)
    center = arm.data.xpos[body]
    target = handle - axis * 0.175 + [0.135, 0.0, 0.0]
    target[2] = center[2] + 0.027
    step = transfer(arm, body, center + offset, hand, target + offset, hand, handle[2] + 0.129, width)
    if step:
        return dict(step, operator="clear_access", container="worktop", relation="on")
    return None


def _place(arm, goal, op, variant):
    from scipy.spatial.transform import Rotation as R

    item = goal.intent.item
    model, data = arm.model, arm.data
    body = model.body(goal.payload + "_main").id
    if item == "drawer bowl" and goal.intent.goal == "drawer_open_store":
        yaw, pitch = variant
        bowl = DishTask("inside", goal.cabinet, "top", goal.payload + "_main")
        step = _dish(arm, yaw, bowl, inside=True, pitch=pitch)
        return {**step, **_identity(goal, op)} if step else None
    offset, hand, width = variant
    grip = data.xpos[body] + offset
    _, drawer_joint, axis, handle = _handle(arm, goal)
    landing_hand = hand
    via = None
    if op == "top_place":
        landing = data.site_xpos[model.site(goal.surface).id] + offset + [0, 0, 0.038]
    else:
        site = data.site_xpos[model.site(goal.drawer).id]
        landing = site + offset - axis * 0.016
        landing[2] = handle[2] + (0.143 if item == "drawer wine" else 0.021)
        if item == "drawer bowl":
            opening = -data.qpos[drawer_joint.qposadr[0]]
            # Center the rim between the lip and the next drawer.
            narrow = opening < 0.146
            angled = narrow and goal.payload == "akita_black_bowl_1"
            landing = handle + offset + axis * min(0.086, opening - (0.055 if angled else 0.062))
            landing[2] = handle[2] + (0.086 if angled else 0.073 if narrow else 0.066)
            if angled:
                landing_hand = R.from_euler("x", 0.21 * axis[1]).as_matrix() @ hand
        if item == "drawer pudding":
            landing_hand = down(0.0)
            landing += axis * 0.018
            landing[2] += 0.025
        if item == "drawer wine":
            landing -= axis * 0.024
            landing[2] += 0.036
        if goal.intent.goal == "drawer_tip_close" and item == "drawer wine":
            landing = handle + axis * 0.076 + [-0.026, 0.0, 0.145]
            landing_hand = R.from_euler("y", 0.475).as_matrix() @ hand
            via = handle - axis * 0.036 + [0.0, 0.0, 0.206]
        elif "tip" in goal.intent.goal:
            landing = handle + axis * 0.054 + [0.0, 0.0, 0.083]
            landing_hand = R.from_euler("x", 1.26 * axis[1]).as_matrix() @ hand
    cruise = max(grip[2] + 0.138, landing[2] + (0.088 if op == "top_place" else 0.127))
    if via is not None:
        cruise = grip[2] + 0.135
    step = transfer(arm, body, grip, hand, landing, landing_hand, cruise, width, via=via)
    if step:
        if via is not None:
            predict_settling(arm)
            # Require a nearly horizontal bottle before searching for a
            # collision-free closing motion. Still verify both effects live.
            if abs(data.xmat[body, 8]) > 0.16:
                return None
            step["predicted_settle_s"] = 0.42
        return {**step, **_identity(goal, op)}
    return None


def solve(env):
    ref = f"{env.case.env_id}/{env.case.task_id}"
    goal = binding(ref)
    if not goal:
        return [], dict(reason="unbound_drawer_conjunction")
    sim = _sim(env)
    initial = _Panda(sim)
    start = initial.data.qpos[initial.q].copy()
    problem = _problem(
        goal,
        obstruction=goal.intent.level == "bottom"
        and goal.intent.item in ("", "drawer wine")
        and "akita_black_bowl_1_main" in initial.names,
    )
    stats = SearchStats()

    def refine(operator, prefix):
        op = operator.name
        for variant in _variants(initial, goal, op):
            trial = _ServoArm(sim)
            if prefix:
                trial.data.qpos[:] = prefix[-1][1]
                trial.mj.mj_fwdPosition(trial.model, trial.data)
            q0 = trial.data.qpos[trial.q].copy()
            if op == "clear_access":
                move = _clear_access(trial, goal, variant)
            elif op == "open":
                move = _drawer(
                    trial, variant, "top", goal.cabinet, retreat=bool(goal.payload), fully_open=True
                )
            elif op == "shut":
                move = _push(trial, goal, variant)
            else:
                move = _place(trial, goal, op, variant)
            if move:
                witness = trial.motion(move, q0)
                if op in ("open", "shut", "clear_access"):
                    witness["servo_waypoints"] = trial.endpoints
                if op == "shut":
                    witness["grasp"] = "nonprehensile"
                yield witness, trial.data.qpos.copy(), trial.checked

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
                collision_scope="sampled_arm_with_payload_and_drawer_travel",
                dynamics_verified=False,
                pending=["release_settling", "slide_contact", "native_goal"],
            )
        )
    return plans, dict(**problem.pddl(), search=asdict(stats))
