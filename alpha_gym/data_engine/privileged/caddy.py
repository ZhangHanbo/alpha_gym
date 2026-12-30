"""Ground a book insertion from the BDDL compartment and actual book shape."""

from __future__ import annotations

import re
from itertools import product

import numpy as np

from ..planning.goals import ground
from ..tasks.catalog import registered
from ..tasks.language import runtime_ref, source_ref
from ..tasks.upstream import definition
from .libero_planner import _Panda
from .tabletop import down, single_transfer, transfer

BACK = "desk_caddy_1_back_contain_region"
VESSELS = {"yellow and white mug": "white_yellow_mug_1", "black desk bowl": "black_bowl_1"}


def _vessel(instruction):
    from ..harness.adapters.libero_caddy import vessel

    return VESSELS.get(vessel(instruction))


def vessel_binding(ref):
    name = _vessel(registered(ref)["instruction"])
    if name and ground(definition(source_ref(ref))["problem"]) == ("and", ("in", name, BACK)):
        return name
    return None


def vessel_agrees(moves, instruction):
    name = _vessel(instruction)
    if not name or len(moves) != 1:
        return False
    expected = dict(
        operator="carry", object=name + "_main", relation="inside", container=BACK, compartment="back"
    )
    return all(moves[0].get(k) == v for k, v in expected.items())


def solve_vessel(env):
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    name = vessel_binding(runtime_ref(env))
    if not name:
        return [], {"reason": "not_a_caddy_vessel"}
    bowl = name == "black_bowl_1"

    def sampler(sim):
        lateral = (0.047, 0.044, -0.047) if bowl else (0.060, -0.024)
        center = 0.0 if bowl else 0.018
        for dy, offset, pitch, height, dx in product(
            lateral, (0.0, 0.004, -0.004), (0.1, 0.0, 0.17), (0.082, 0.100, 0.118), (0.012, 0.017, 0.006)
        ):
            arm = _Panda(sim)
            d, m = arm.data, arm.model
            link = m.body(name + "_main").id
            depth = (0.030 if bowl else 0.085) + offset
            grip = d.xpos[link] + [0, dy, depth]
            box = d.site_xpos[m.site(BACK).id]
            target = box + [dx, dy - center, depth + height]
            cruise = box[2] + 0.195 + depth
            via = np.r_[0.5 * (grip[:2] + target[:2]), cruise]
            orient = Rotation.from_euler("Y", pitch).as_matrix() @ down(0.0)
            move = transfer(arm, link, grip, down(0.0), target, orient, cruise, 0.0018, via=via)
            if move:
                yield arm, dict(**move, relation="inside", container=BACK, compartment="back")

    return single_transfer(env, sampler)


def binding(ref):
    goal = ground(definition(ref)["problem"])
    if len(goal) != 2 or goal[0] != "and" or goal[1][:2] != ("in", "black_book_1"):
        return None
    match = re.fullmatch(r"desk_caddy_1_(left|right|front|back)_contain_region", goal[1][2])
    return match[1] if match else None


def solve(env):
    slot = binding(f"{env.case.env_id}/{env.case.task_id}")
    if not slot:
        return [], {"reason": "not_a_book_compartment"}

    def sampler(sim):
        for height, yaw, adjustment in product(
            (0.036, 0.043, 0.028), (-np.pi / 2, np.pi / 2), (0.0, 0.010, -0.012)
        ):
            arm = _Panda(sim)
            d, m = arm.data, arm.model
            link = m.body("black_book_1_main").id
            (geom,) = np.flatnonzero((m.geom_bodyid == link) & (m.geom_contype != 0))
            axis = d.geom_xmat[geom].reshape(3, 3)[:, 0]
            start = (np.arctan2(-axis[0], axis[1]) + np.pi / 2) % np.pi - np.pi / 2
            source = d.geom_xpos[geom].copy() + [0.0, 0.0, height]
            cabinet = m.body("desk_caddy_1_main").id
            site = m.site(f"desk_caddy_1_{slot}_contain_region").id
            target = d.site_xpos[site].copy()
            # Keep the spine vertical and guide its lower edge between the
            # walls. Approach from above with room for opening both fingers.
            target[2] += height + 0.068 + min(0.053, m.site_size[site, 2] - 0.024) + adjustment
            cruise = d.xpos[cabinet, 2] + 0.278 + height
            gap = float(m.geom_aabb[geom, 3] - 0.002)
            move = transfer(arm, link, source, down(start), target, down(yaw), cruise, gap)
            if move is not None:
                yield arm, dict(**move, relation="inside", container=m.site(site).name, compartment=slot)

    return single_transfer(env, sampler)
