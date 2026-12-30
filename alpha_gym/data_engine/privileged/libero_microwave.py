"""Ground LIBERO door and containment goals on the private Panda planning copy."""

from __future__ import annotations

from dataclasses import asdict
from itertools import product

import numpy as np

from ..harness.adapters.libero_microwave import requested
from ..planning.goals import ground
from ..planning.symbolic import Fact, Operator, Problem, SearchStats, search
from ..tasks.catalog import registered
from ..tasks.language import runtime_ref, source_ref
from ..tasks.upstream import definition
from .libero import _sim
from .libero_planner import _ServoArm
from .tabletop import down, predict_settling, transfer

DOOR = "microwave_1_microdoorroot"
OBSTACLE = "white_yellow_mug_1_main"
CLEAR = dict(operator="clear_access", object=OBSTACLE, relation="on", container="worktop")
REGION = "microwave_1_heating_region"
CUPS = {
    "yellow and white mug": "white_yellow_mug_1",
    "white mug": "porcelain_mug_1",
    "red mug": "red_coffee_mug_1",
}


def binding(ref):
    intent = requested(registered(ref)["instruction"])
    if not intent:
        return None
    clauses: list[Fact] = [("open" if intent.goal == "microwave_pull" else "close", "microwave_1")]
    if intent.cup:
        clauses.append(("in", CUPS[intent.cup], REGION))
    expr = ground(definition(source_ref(ref))["problem"])
    return intent if expr and expr[0] == "and" and sorted(expr[1:]) == sorted(clauses) else None


def identities(intent):
    if intent.cup:
        yield dict(
            operator="load_mug", object=CUPS[intent.cup] + "_main", relation="inside", container=REGION
        )
    yield dict(operator="pull_door" if intent.goal == "microwave_pull" else "push_door", object=DOOR)


def agrees(moves, instruction, goal):
    intent = requested(instruction)
    if not intent or goal != intent.goal:
        return False
    if moves and moves[0].get("operator") == "clear_access":
        if (
            intent.goal == "microwave_pull"
            or intent.cup == "yellow and white mug"
            or any(moves[0].get(k) != v for k, v in CLEAR.items())
        ):
            return False
        moves = moves[1:]
    expected = list(identities(intent))
    return len(moves) == len(expected) and all(
        m.get(k) == v for m, e in zip(moves, expected, strict=True) for k, v in e.items()
    )


def _problem(intent, blocked=False):
    actuator: Fact = ("free", "panda")
    opened: Fact = ("panel_open", "microwave")
    closed: Fact = ("panel_closed", "microwave")
    objects = {"panda": "actuator", "microwave": "hinged_fixture"}
    opening = intent.goal == "microwave_pull"
    initial = {actuator, closed if opening else opened}
    goals = {opened if opening else closed}
    required = set(initial)
    operations = []
    if blocked:
        objects["access"] = "stage"
        clear: Fact = ("completed", "access")
        operations.append(Operator("clear_access", frozenset(required), frozenset({clear})))
        required.add(clear)
    if intent.cup:
        objects.update(mug="item", chamber="slot")
        placed: Fact = ("placed", "mug", "chamber")
        resources = frozenset({("available", "mug"), ("vacant", "chamber")})
        initial.update(resources)
        goals.add(placed)
        operations.append(
            Operator("load_mug", frozenset(required | resources), frozenset({placed}), resources)
        )
        required.add(placed)
    operations.append(
        Operator(
            "pull_door" if opening else "push_door",
            frozenset(required),
            frozenset({opened if opening else closed}),
            frozenset({closed if opening else opened}),
        )
    )
    return Problem(objects, frozenset(initial), frozenset(goals), tuple(operations))


def _panel(arm, opening, variant):
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    m, d = arm.model, arm.data
    door = m.body(DOOR).id
    index = m.joint("microwave_1_microjoint").qposadr[0]
    start = float(d.qpos[index])
    if (opening and abs(start) > 0.01) or (not opening and not -2.13 <= start <= -1.28):
        return None
    pivot = d.xpos[door].copy()
    basis = d.xmat[m.body("microwave_1_main").id].reshape(3, 3).copy()
    radius, offset, height, pitch = variant

    def point(a, depth=offset, z=height):
        x, y = np.cos(a), np.sin(a)
        return pivot + basis @ np.array([x * radius - y * depth, y * radius + x * depth, z])

    def follow(qpos, actual):
        # Advance only the hinge coordinate on the planning copy. No simulator
        # state is changed when the witness is executed.
        v = basis.T @ (actual - pivot)
        a = np.arctan2(v[1], v[0]) - np.arctan2(offset, radius)
        qpos[index] = np.clip(a, -2.094 if opening else start, 0.0)

    if opening:
        grip = point(0.0)
        for pos in (point(0.0, z=0.16), grip):
            if not arm.travel(pos, down(np.pi / 2), door):
                return None
        if not arm.pinch(grip, down(np.pi / 2), door, 0.0085):
            return None
        for a in np.linspace(-0.18, -1.36, 8):
            tilt = np.clip((a + 0.54) * pitch, -0.37, 0.0)
            r = Rotation.from_euler("y", tilt).as_matrix() @ down(a + np.pi / 2)
            if not arm.travel(point(a), r, door, half_width=0.0085, attachment=follow):
                return None
    else:
        if not arm.travel(arm.point, d.site_xmat[arm.site].reshape(3, 3).copy(), door, half_width=0.001):
            return None
        for pos in (point(start, -0.084, 0.17), point(start, -0.084)):
            if not arm.travel(pos, down(0), door, half_width=0.001):
                return None
        for a in np.linspace(start, pitch, 12):
            if not arm.travel(point(a), down(0), door, half_width=0.001, attachment=follow):
                return None
    return dict(
        servo_waypoints=arm.endpoints, track_rotation=True, hinge_travel_rad=float(d.qpos[index] - start)
    )


def _blocked(arm, intent):
    """Scan the swept door before committing to a path past the second mug."""
    if intent.goal == "microwave_pull" or intent.cup == "yellow and white mug":
        return False
    m, d = arm.model, arm.data
    if OBSTACLE not in arm.names:
        return False
    index = m.joint("microwave_1_microjoint").qposadr[0]
    start = float(d.qpos[index])
    ids = {m.body(OBSTACLE).id, m.body(DOOR).id}
    try:
        for a in np.linspace(start, 0.0, 40):
            d.qpos[index] = a
            arm.mj.mj_fwdPosition(m, d)
            if any(set(m.geom_bodyid[[c.geom1, c.geom2]]) == ids for c in d.contact[: d.ncon]):
                return True
    finally:
        d.qpos[index] = start
        arm.mj.mj_fwdPosition(m, d)
    return False


def _clear(arm, variant):
    dy, x, y = variant
    link = arm.model.body(OBSTACLE).id
    grip = arm.data.xpos[link] + [0, dy, 0.085]
    destination = grip + [x, y, 0.009]
    move = transfer(arm, link, grip, down(0), destination, down(0), 1.146, 0.0018)
    if move:
        predict_settling(arm)
    return move


def _mugs(cup):
    from .setting import _GRIPS

    _, offsets, z, centre, width = _GRIPS[CUPS[cup]]
    return (
        (off, z, centre, width, sign, x, pitch, height)
        for x, pitch, height, off, sign in product(
            (-0.04, -0.061) if cup == "yellow and white mug" else (-0.061, -0.04),
            (1.43, 1.35, 1.55),
            (0.091, 0.084, 0.099) if cup == "red mug" else (0.102, 0.11, 0.117),
            offsets,
            (1, -1),
        )
    )


def _load(arm, cup, variant):
    from scipy.spatial.transform import Rotation

    off, z, centre, width, sign, x, pitch, height = variant
    m, d = arm.model, arm.data
    link = m.body(CUPS[cup] + "_main").id
    housing = d.xpos[m.body("microwave_1_main").id].copy()
    grip = d.xpos[link] + [0, off, z]
    target = housing + [x - sign * (off - centre), -0.061 if cup == "white mug" else -0.065, height]
    entry = target - [0, 0.139, 0]
    r = Rotation.from_euler("x", pitch).as_matrix() @ down(sign * np.pi / 2)
    cross = housing[1] < 0
    cruise = 1.245 if cross else 1.186
    via = np.r_[(grip[:2] + entry[:2]) * 0.5, cruise]
    move = transfer(
        arm,
        link,
        grip,
        down(0),
        target,
        r,
        cruise,
        width,
        via=via,
        entry=entry,
        clearance=None if cup == "red mug" else np.array([0.0, 0.0, -0.020]),
    )
    if move:
        move["servo_waypoints"] = arm.endpoints
        predict_settling(arm)
        rel = d.xpos[link] - housing
        if not (-0.144 < rel[0] < 0.064 and -0.088 < rel[1] < 0.081 and 0.015 < rel[2] < 0.174):
            return None
    return move


def _variants(op, intent):
    if op == "clear_access":
        return product(
            (0.060, -0.024),
            (-0.265, -0.238, 0.081) if intent.cup else (-0.032, 0.018, 0.061),
            (-0.133, -0.169, -0.094),
        )
    if op == "pull_door":
        return product((0.2375,), (-0.054,), (0.066, 0.069, 0.071, 0.063), (0.36, 0.45, 0.28))
    if op == "push_door":
        return product((0.155, 0.135, 0.170, 0.123, 0.182), (-0.047, -0.040), (0.066, 0.047, 0.075), (0.165,))
    return _mugs(intent.cup)


def solve(env):
    intent = binding(runtime_ref(env))
    if not intent:
        return [], dict(reason="inconsistent_microwave_goal")
    sim = _sim(env)
    initial = _ServoArm(sim)
    start = initial.data.qpos[initial.q].copy()
    problem = _problem(intent, _blocked(initial, intent))
    steps = {m["operator"]: m for m in identities(intent)}
    steps["clear_access"] = CLEAR
    stats = SearchStats()

    def refine(op, prefix):
        for variant in _variants(op.name, intent):
            arm = _ServoArm(sim)
            if prefix:
                arm.data.qpos[:] = prefix[-1][1]
                arm.mj.mj_fwdPosition(arm.model, arm.data)
            q0 = arm.data.qpos[arm.q].copy()
            if op.name == "clear_access":
                move = _clear(arm, variant)
            elif op.name == "load_mug":
                move = _load(arm, intent.cup, variant)
            else:
                move = _panel(arm, op.name == "pull_door", variant)
            if move:
                motion = arm.motion({**move, **steps[op.name]}, q0)
                if op.name == "push_door":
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
                collision_scope="sampled_arm_payload_and_microwave_hinge",
                dynamics_verified=False,
                pending=["door_contact", "native_goal"],
            )
        )
    return plans, dict(**problem.pddl(), search=asdict(stats))
