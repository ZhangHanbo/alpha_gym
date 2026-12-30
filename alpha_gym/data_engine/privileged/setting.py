"""Ground every place setting against the task predicates, then refine it in MuJoCo."""

from __future__ import annotations

from dataclasses import asdict
from itertools import product

import numpy as np

from ..harness.adapters.libero_setting import requested
from ..planning.goals import ground
from ..planning.symbolic import Operator, Problem, SearchStats, search
from ..tasks.catalog import registered
from ..tasks.language import runtime_ref, source_ref
from ..tasks.upstream import definition
from .libero import _sim
from .libero_planner import _Panda
from .tabletop import down, transfer

# Bilateral contact hypotheses in the object frame, independent of the
# colour-based estimator. Positive and negative rims are separate grasps.
_GRIPS = {
    "red_coffee_mug_1": ("red mug", (0.050, 0.047, -0.016), 0.112, 0.016, 0.0020),
    "porcelain_mug_1": ("white mug", (0.028, -0.057), 0.089, -0.015, 0.0025),
    "white_yellow_mug_1": ("yellow and white mug", (0.060, -0.024), 0.085, 0.018, 0.0018),
    "chocolate_pudding_1": ("pudding pack", (0.0,), 0.002, 0.0, 0.013),
    "green_chocolate_pudding_1": ("pudding pack", (0.0,), 0.002, 0.0, 0.013),
}
_REGIONS = {
    "study_table_desk_caddy_right_region": "right of the caddy",
    "kitchen_table_porcelain_mug_front_region": "front of the white mug",
    "living_room_table_plate_left_region": "left of the plate",
    "living_room_table_plate_right_region": "right of the plate",
    "living_room_table_yellow_plate_right_region": "right of the plate",
}


def _plates(problem):
    labels = {}
    for fact in problem["initial"]:
        if len(fact) != 3 or fact[0].lower() != "on":
            continue
        obj, site = fact[1:]
        for prefix in ("plate", "yellow_plate"):
            if obj not in (prefix + "_1", prefix + "_2"):
                continue
            for loc in ("init", "left", "right"):
                if site == f"living_room_table_{prefix}_{loc}_region":
                    labels[obj] = ("" if loc == "init" else loc + " ") + "dessert plate"
    return labels


def binding(ref):
    problem = definition(source_ref(ref))["problem"]
    expr = ground(problem)
    if expr[0] != "and" or len(expr) not in (2, 3):
        return ()
    labels = {**_plates(problem), **_REGIONS}
    placements = []
    for atom in expr[1:]:
        if len(atom) != 3 or atom[0] != "on" or atom[1] not in _GRIPS or atom[2] not in labels:
            return ()
        placements.append((atom[1], atom[2], labels[atom[2]]))
    # Some perturbations modify the BDDL without updating the utterance.
    # A teacher that solves a different task cannot train this instruction.
    inferred = [(_GRIPS[obj][0], site) for obj, _, site in placements]
    intent = requested(registered(ref)["instruction"])
    return tuple(placements) if sorted(inferred) == sorted(intent) else ()


def agrees(moves, instruction):
    intent = requested(instruction)
    if not intent or len(moves) != len(intent):
        return False
    observed = []
    for move in moves:
        if move.get("operator") != "carry" or move.get("relation") != "on":
            return False
        name = move.get("object")
        match = next((n for n in _GRIPS if name == n + "_main"), None)
        dest = move.get("destination")
        site = move.get("container")
        if match is None or not isinstance(site, str) or not isinstance(dest, str):
            return False
        if site in _REGIONS:
            if dest != _REGIONS[site]:
                return False
        elif dest not in ("left dessert plate", "right dessert plate", "dessert plate") or site not in {
            prefix + ("_2" if dest == "right dessert plate" else "_1") for prefix in ("plate", "yellow_plate")
        }:
            return False
        observed.append((_GRIPS[match][0], dest))
    return sorted(observed) == sorted(intent)


def _sample(arm, assignment, offset, height, adjust, angle, *, separation=0.0):
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    name, site, label = assignment
    _, _, z, center, gap = _GRIPS[name]
    m, d = arm.model, arm.data
    link = m.body(name + "_main").id
    grip = d.xpos[link] + [0.0, offset, z + height]
    # Near the pedestal a centre pinch folds the elbow through its hard
    # limit. The flat carton has room for a small longitudinal offset.
    pudding = _GRIPS[name][0] == "pudding pack"
    if pudding and grip[0] < -0.210:
        grip[0] += 0.012
    caddy = label == "right of the caddy"
    lift = 0.230
    if caddy:
        target = d.site_xpos[m.site(site).id].copy()
        # At the desk the book can obstruct the outside finger. Move the
        # pinch along the curved rim to approach clear of the book.
        if name == "white_yellow_mug_1":
            grip[:2] += [0.010, -0.001]
        if name in ("porcelain_mug_1", "white_yellow_mug_1"):
            # Constrain the cup's centre. Clipping the fingers to the site
            # bounds drags the attached cup through the caddy wall.
            target[:2] += [0.031 if angle else 0.035, offset - center + 0.027]
            lift = 0.172
        else:
            target[:2] += [0.029 if angle else 0.035, float(np.clip(offset - center + 0.017, 0.005, 0.051))]
            lift = 0.151
        target[2] = grip[2] + (0.084 if angle else 0.061)
    elif site in _REGIONS:
        target = d.site_xpos[m.site(site).id].copy()
        target[1] += offset - center
        if pudding:
            # A centre-to-centre plan can hit the rim of an off-centre
            # mug. Search within the actual BDDL region for free space.
            room = max(0.0, m.site_size[m.site(site).id, 1] - 0.020)
            target[1] += (1 if label.startswith("right") else -1) * min(room, separation)
        target[2] = grip[2] + 0.048
    else:
        target = d.xpos[m.body(site + "_main").id] + [0.0, offset - center, z + height + 0.026]
    target[2] += adjust
    cruise = grip[2] + lift
    rotation = Rotation.from_euler("Y", angle).as_matrix() @ down(0.0)
    # Pitch as the arm retracts instead of pitching at maximum extension.
    via = np.r_[0.56 * grip[:2] + 0.44 * target[:2], cruise + 0.025] if caddy else None
    move = transfer(arm, link, grip, down(0.0), target, rotation, cruise, gap, via=via)
    if move:
        return dict(**move, relation="on", container=site, destination=label)
    return None


def solve(env):
    placements = binding(runtime_ref(env))
    if not placements:
        return [], {"reason": "inconsistent_place_setting"}
    sim = _sim(env)
    initial = _Panda(sim)
    start = initial.data.qpos[initial.q].copy()
    objects = {"panda": "actuator"}
    facts = {("free", "panda")}
    goals = set()
    operators = []
    for i in range(len(placements)):
        item, site = f"item{i}", f"slot{i}"
        objects.update({item: "item", site: "slot"})
        pre = frozenset({("available", item), ("vacant", site)})
        effect = ("placed", item, site)
        facts.update(pre)
        goals.add(effect)
        operators.append(Operator(f"set{i}", pre | {("free", "panda")}, frozenset({effect}), pre))
    problem = Problem(objects, frozenset(facts), frozenset(goals), tuple(operators))
    stats = SearchStats()

    def refine(op, prefix):
        assignment = placements[int(op.name[3:])]
        name, _, label = assignment
        angles = (0.17, 0.13, 0.20, 0.27, 0.0) if label == "right of the caddy" else (0.0,)
        margins = (0.023, 0.030, 0.0) if _GRIPS[name][0] == "pudding pack" and len(placements) > 1 else (0.0,)
        for height, offset, angle, separation, shift in product(
            (0.0, 0.005, -0.005), _GRIPS[name][1], angles, margins, (0.0, 0.012)
        ):
            arm = _Panda(sim)
            if prefix:
                arm.data.qpos[:] = prefix[-1][1]
                arm.mj.mj_fwdPosition(arm.model, arm.data)
            q0 = arm.data.qpos[arm.q].copy()
            move = _sample(arm, assignment, offset, height, shift, angle, separation=separation)
            if move:
                yield arm.motion(move, q0), arm.data.qpos.copy(), arm.checked

    answers = []
    for order, choices in search(problem, refine, stats=stats):
        moves = [v[0] for v in choices]
        answers.append(
            dict(
                moves=moves,
                operators=order,
                cost=sum(m["joint_length_rad"] for m in moves),
                initial_joints={"primary": start.tolist()},
                collision_scope="sampled_mujoco_scene_and_attached_payload",
                samples=sum(n for _, _, n in choices),
                dynamics_verified=False,
                pending=["grasp_retention", "plate_or_region", "native_goal"],
            )
        )
    return answers, dict(**problem.pddl(), search=asdict(stats))
