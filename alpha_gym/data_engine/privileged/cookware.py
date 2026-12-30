"""Ground exact cookware goals, including burner state and two distinct support locations."""

from __future__ import annotations

from dataclasses import asdict
from itertools import product
from typing import NamedTuple

import numpy as np

from ..harness.adapters.libero_cookware import PAIR, PAN, SHELF, Intent, requested
from ..planning.goals import ground
from ..planning.symbolic import Fact, Operator, Problem, SearchStats, search
from ..tasks.catalog import registered
from ..tasks.language import runtime_ref, source_ref
from ..tasks.upstream import definition
from .libero import _sim
from .libero_planner import _Panda
from .stove import _turn
from .tabletop import down, transfer


class Binding(NamedTuple):
    intent: Intent
    fixture: str
    objects: tuple[str, ...]

    @property
    def site(self):
        suffix = {
            "pan_shelf_top": "top_side",
            "pan_shelf_middle": "top_region",
            "pan_shelf_bottom": "bottom_region",
        }.get(self.intent.goal, "cook_region")
        return f"{self.fixture}_{suffix}"

    @property
    def predicate(self):
        return "in" if self.intent.goal in ("pan_shelf_middle", "pan_shelf_bottom") else "on"

    @property
    def turn(self):
        return self.intent.goal == "burner_start_place"

    @property
    def preserve(self):
        return self.intent.items[0] in PAIR

    def goal_atoms(self):
        for obj in self.objects:
            yield self.predicate, obj, self.site
        if self.turn or self.preserve:
            yield "turnon", self.fixture

    def motion(self, index):
        return dict(
            operator="place_cookware",
            object=self.objects[index] + "_main",
            relation="inside" if self.predicate == "in" else "on",
            container=self.site,
            slot=index,
        )


def _candidates(instruction):
    intent = requested(instruction)
    if intent is None:
        return
    fixtures = (
        ("wooden_two_layer_shelf_1",) if intent.support == SHELF else ("flat_stove_1", "yellow_stove_1")
    )
    for name in fixtures:
        if intent.items == (PAN,):
            yield Binding(intent, name, ("chefmate_8_frypan_1",))
        else:
            for pot in ("moka_pot", "yellow_moka_pot"):
                # Region names and image coordinates order the left and right pots.
                ids = tuple(f"{pot}_{2 if item == 'left moka pot' else 1}" for item in intent.items)
                yield Binding(intent, name, ids)


def binding(ref):
    problem = definition(source_ref(ref))["problem"]
    expr = ground(problem)
    if not expr or expr[0] != "and":
        return None
    for target in _candidates(registered(ref)["instruction"]):
        if sorted(expr[1:]) != sorted(target.goal_atoms()):
            continue
        if target.preserve:
            if ["Turnon", target.fixture] not in problem["initial"]:
                continue
            if len(target.objects) == 1:
                side = target.intent.items[0].split()[0]
                if not any(
                    len(atom) == 3
                    and atom[0] == "On"
                    and atom[1] == target.objects[0]
                    and atom[2].endswith(f"_{side}_init_region")
                    for atom in problem["initial"]
                ):
                    continue
        return target
    return None


def agrees(moves, instruction, effect):
    for target in _candidates(instruction):
        if target.intent.goal != effect or len(moves) != len(target.objects) + int(target.turn):
            continue
        if target.turn and (
            moves[0].get("operator") != "stove_on" or moves[0].get("handle") != target.fixture + "_button"
        ):
            continue
        placements = moves[int(target.turn) :]
        if all(
            type(move.get("slot")) is int and all(move.get(k) == v for k, v in target.motion(i).items())
            for i, move in enumerate(placements)
        ):
            return True
    return False


def _problem(target):
    objects = {"panda": "actuator"}
    free = ("free", "panda")
    start = {free}
    goals: set[Fact] = set()
    ops = []
    powered = ("activated", "burner")
    if target.turn or target.preserve:
        objects["burner"] = "switch"
        goals.add(powered)
        if target.turn:
            off = ("inactive", "burner")
            start.add(off)
            ops.append(Operator("stove_on", frozenset({free, off}), frozenset({powered}), frozenset({off})))
        else:
            start.add(powered)
    for i in range(len(target.objects)):
        obj, slot = f"vessel{i}", f"slot{i}"
        objects.update({obj: "item", slot: "slot"})
        remove = frozenset({("available", obj), ("vacant", slot)})
        start.update(remove)
        pre = {free, *goals}
        effect = ("placed", obj, slot)
        goals.add(effect)
        ops.append(Operator(f"place{i}", frozenset(pre) | remove, frozenset({effect}), remove))
    return Problem(objects, frozenset(start), frozenset(goals), tuple(ops))


def _variants(target, op):
    if op == "stove_on":
        yield from product((0.0, -0.16), (0.036, 0.033, 0.039), (0.009, 0.005, 0.002), (-0.004, 0.0))
    elif target.intent.items == (PAN,):
        approaches = list(product((0.163, 0.15, 0.141, 0.18, 0.199), (0.0, 0.28, 0.49)))
        # At the stove a second vessel can occupy the wrist's approach
        # volume. Test the handle root with the palm farther outboard.
        if target.intent.support != SHELF:
            approaches.extend(product((0.141, 0.129), (0.60, 0.69)))
        for (distance, tilt), lift in product(approaches, (0.0, 0.005, -0.004)):
            yield [0.0, distance, 0.041 + (distance - 0.163) * 0.22 + lift], tilt, 0.009
        if target.intent.support != SHELF:
            # A neighbouring pot can block even the tilted outer grip.
            # Pinch nearer the bowl, just above the sloped handle root.
            for tilt, lift in product((0.85, 0.76), (0.004, 0.0)):
                yield [0.0, 0.12, 0.041 + (0.12 - 0.163) * 0.22 + lift], tilt, 0.009
    else:
        for y, z in product((-0.066, -0.072, -0.058, -0.076), (0.054, 0.05, 0.06, 0.045)):
            yield [0.0, y, z], 0.0, 0.004


def _place(arm, target, i, offset, tilt, width):
    from scipy.spatial.transform import Rotation as R  # type: ignore[import-untyped]

    name = target.objects[i]
    body = arm.model.body(name + "_main").id
    grip = arm.data.xpos[body] + offset
    orientation = R.from_euler("x", tilt).as_matrix() @ down(np.pi / 2)
    center = arm.data.site_xpos[arm.model.site(target.site).id].copy()
    pan = target.intent.items[i] == PAN
    entry = None
    delivery = orientation
    distant = len(target.objects) == 2 and center[0] > 0.11
    if target.predicate == "in":
        center += [0.0, 0.038, -0.042 if target.intent.goal == "pan_shelf_middle" else -0.022]
        entry = center + offset + [0.0, 0.192, 0.0]
    elif target.intent.support == SHELF:
        center[2] += 0.045
    elif distant:
        center[0] = min(center[0] - 0.011, 0.17) if i else center[0] - 0.030
        center[1] += 0.055 if i else -0.043
        center[2] += 0.125
        delivery = down(0.0)
        offset = delivery @ orientation.T @ offset
    else:
        center[2] += 0.094 if pan else 0.151
        if len(target.objects) == 2:
            center[0] += 0.05 if i else -0.05
    landing = center + offset
    cruise = 1.146 if distant else max(grip[2] + 0.16, landing[2] + 0.105)
    move = transfer(arm, body, grip, orientation, landing, delivery, cruise, width, entry=entry)
    return {**move, **target.motion(i)} if move else None


def solve(env):
    target = binding(runtime_ref(env))
    if target is None:
        return [], dict(reason="inconsistent_cookware_request")
    sim = _sim(env)
    initial = _Panda(sim)
    start = initial.data.qpos[initial.q].copy()
    stats = SearchStats()
    problem = _problem(target)

    def refine(operator, prefix):
        for variant in _variants(target, operator.name):
            arm = _Panda(sim)
            if prefix:
                arm.data.qpos[:] = prefix[-1][1]
                arm.mj.mj_fwdPosition(arm.model, arm.data)
            q0 = arm.data.qpos[arm.q].copy()
            if operator.name == "stove_on":
                button = arm.model.body(target.fixture + "_button").id
                step = _turn(arm, button, "stove_on", *variant)
            else:
                step = _place(arm, target, int(operator.name[5:]), *variant)
            if step:
                yield arm.motion(step, q0), arm.data.qpos.copy(), arm.checked

    plans = []
    for ops, choices in search(problem, refine, stats=stats):
        moves = [x[0] for x in choices]
        plans.append(
            dict(
                moves=moves,
                operators=ops,
                cost=sum(x["joint_length_rad"] for x in moves),
                initial_joints={"primary": start.tolist()},
                samples=sum(x[2] for x in choices),
                collision_scope="sampled_arm_with_knob_and_payload",
                dynamics_verified=False,
                pending=["knob_friction", "grasp_retention", "stability", "native_goal"],
            )
        )
    return plans, dict(**problem.pddl(), search=asdict(stats))
