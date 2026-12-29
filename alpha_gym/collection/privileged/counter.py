"""Refine a grounded single counter transfer with sampled bilateral grasps."""

from __future__ import annotations

from itertools import product

import numpy as np

from ..harness.adapters.libero_counter import requested
from ..planning.goals import ground
from ..tasks.catalog import registered
from ..tasks.upstream import definition
from .libero_planner import _Panda
from .tabletop import down, single_transfer, transfer

_OBJECTS = {
    "akita_black_bowl_1": ("counter bowl", "front black bowl", "left serving bowl"),
    "bigger_akita_black_bowl_1": ("counter bowl",),
    "akita_black_bowl_2": ("middle black bowl",),
    "white_bowl_1": ("white bowl",),
    "cream_cheese_1": ("cheese packet",),
    "red_cream_cheese_1": ("cheese packet",),
    "wine_bottle_1": ("wine bottle",),
    "white_bottle_1": ("wine bottle",),
    "plate_1": ("counter plate",),
    "yellow_plate_1": ("counter plate",),
}
_SITES = {
    "cabinet surface": ("wooden_cabinet_1_top_side", "white_cabinet_1_top_side", "yellow_cabinet_1_top_side"),
    "shelf surface": ("wooden_two_layer_shelf_1_top_side",),
    "rack surface": ("wine_rack_1_top_region", "brown_rack_1_top_region"),
    "burner surface": ("flat_stove_1_cook_region", "yellow_stove_1_cook_region"),
    "counter plate": ("plate_1", "yellow_plate_1"),
    "right of plate": ("kitchen_table_plate_right_region",),
    "counter bowl": ("akita_black_bowl_1", "bigger_akita_black_bowl_1"),
    "middle black bowl": ("akita_black_bowl_2",),
    "rear black bowl": ("akita_black_bowl_3",),
    "tray": ("wooden_tray_1_contain_region",),
}
_SELECTORS = {
    "front black bowl": "front",
    "middle black bowl": "middle",
    "rear black bowl": "back",
    "left serving bowl": "left",
}


def _matches(intent, relation, name, target):
    if not intent:
        return False
    item, dest = intent
    return (
        item in _OBJECTS.get(name, ())
        and target in _SITES.get(dest, ())
        and relation == ("in" if dest == "tray" else "on")
    )


def binding(ref):
    problem = definition(ref)["problem"]
    expr = ground(problem)
    if len(expr) != 2 or expr[0] != "and" or len(expr[1]) != 3:
        return None
    intent = requested(registered(ref)["instruction"])
    if not _matches(intent, *expr[1]):
        return None
    relation, name, site = expr[1]
    # Ordinals alone do not establish relative positions. Require the named
    # front, back, middle or left support in the upstream initial predicates.
    for role, symbol in zip(intent, (name, site), strict=True):
        selector = _SELECTORS.get(role)
        if selector and not any(
            len(x) == 3
            and x[0].lower() == "on"
            and x[1] == symbol
            and x[2].endswith(f"_{selector}_init_region")
            for x in problem["initial"]
        ):
            return None
    return name, site, relation, intent


def agrees(moves, instruction):
    if len(moves) != 1 or moves[0].get("operator") != "carry":
        return False
    move = moves[0]
    obj = move.get("object")
    if not isinstance(obj, str) or not obj.endswith("_main"):
        return False
    return _matches(requested(instruction), move.get("relation"), obj[:-5], move.get("container"))


def _grasps(arm, body, item, *, crowded=False):
    m, d = arm.model, arm.data
    center = d.xpos[body]
    if "bowl" in item:
        ids = np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))
        points = d.geom_xpos[ids] - center
        upper = points[points[:, 2] > points[:, 2].max() - 0.004]
        radius = np.median(np.linalg.norm(upper[:, :2], axis=1))
        height = np.median(upper[:, 2])
        first = (
            np.pi if center[0] > 0.01 and center[2] < 1.0 or item == "white bowl" and center[2] < 1.0 else 0.0
        )
        depths = (0.0, -0.004, 0.004) if item == "white bowl" else (-0.004, 0.0, 0.004)
        if crowded:
            # An oblique pinch leaves the palm outside the adjacent
            # rack and reduces lateral slip compared with an end grip.
            for dz, yaw, dr in product(depths, (-0.44, -0.72, -1.2), (0.0, -0.002, 0.002)):
                hand = down(yaw)
                yield hand[:, 0] * (radius + dr) + [0.0, 0.0, height + dz], hand, 0.0018
        for dz, yaw, dr in product(
            depths, (first, np.pi - first, np.pi / 2, -np.pi / 2), (0.0, -0.002, 0.002)
        ):
            offset = down(yaw)[:, 0] * (radius + dr) + [0.0, 0.0, height + dz]
            yield offset, down(yaw % np.pi), 0.0018
    elif item == "wine bottle":
        for z in (0.129, 0.124, 0.136, 0.114):
            yield np.array([0.0, 0.0, z]), down(0.0), 0.004
    elif item == "cheese packet":
        for dx, yaw in product((0.0, 0.026, 0.015, -0.014, -0.026), (0.0, 0.25, -0.25)):
            yield np.array([dx, 0.0, 0.0035]), down(yaw), 0.0155
    elif item == "counter plate":
        for y, z in product((0.058, 0.056, -0.058, 0.062), (0.010, 0.013, 0.008)):
            yield np.array([0.0, y, z]), down(0.0), 0.004


def _crowded_burner(arm, site):
    """A tall rack on the near side can block a vertical descent."""
    m, d = arm.model, arm.data
    stove = d.site_xpos[m.site(site).id]
    if stove[1] >= 0:
        return False
    for i in range(m.nsite):
        if m.site(i).name in _SITES["rack surface"]:
            dx, dy, dz = d.site_xpos[i] - stove
            if -0.17 < dx < -0.09 and abs(dy) < 0.10 and dz > 0.17:
                return True
    return False


def _placement(arm, site, item, dest, *, crowded=False):
    m, d = arm.model, arm.data
    if site.endswith(("_region", "_side")):
        landing = d.site_xpos[m.site(site).id].copy()
    else:
        landing = d.xpos[m.body(site + "_main").id].copy()
    if dest == "burner surface":
        landing[2] += 0.064
        if landing[1] < 0:
            landing[:2] += [0.062, -0.025] if crowded else [0.043, 0.012]
    elif dest in ("cabinet surface", "shelf surface"):
        landing[2] += 0.026
        landing[0] += 0.072 if landing[0] < -0.33 else -0.025
        if item == "wine bottle":
            landing[1] += 0.014
        elif item == "counter plate" and dest == "cabinet surface" and landing[1] < -0.1:
            # The plate hangs down from the rim grip. Clear the upper
            # drawer before opening, with room for it to tip onto the top.
            landing += [-0.006, -0.070, 0.065]
    elif dest == "rack surface":
        # The high neck pinch on a distant bottle can exceed arm reach.
        # Use the end of the rack closer to the robot base.
        shift = -0.040 if item == "wine bottle" and landing[0] > 0 else 0.035
        landing += [shift, 0.0, 0.044 if item == "cheese packet" else 0.024]
    elif "bowl" in dest:
        landing[2] += 0.105 if item == "cheese packet" else 0.066
    elif dest == "tray":
        landing[2] += 0.045
    elif dest == "right of plate":
        landing[2] += 0.058
    else:
        landing[2] += 0.025
    return landing


def solve(env):
    effect = binding(f"{env.case.env_id}/{env.case.task_id}")
    if effect is None:
        return [], {"reason": "unbound_counter_target"}
    name, site, relation, (item, dest) = effect

    def sample(sim):
        root = _Panda(sim)
        link = root.model.body(name + "_main").id
        crowded = dest == "burner surface" and "bowl" in item and _crowded_burner(root, site)
        target = _placement(root, site, item, dest, crowded=crowded)
        for offset, rotation, gap in _approaches(root, link, item, dest, crowded=crowded):
            grip = root.data.xpos[link] + offset
            for extra in (0.0, 0.018):
                arm = _Panda(sim)
                end = target + offset + [0, 0, extra]
                high = max(grip[2] + 0.14, end[2] + (0.043 if item == "wine bottle" else 0.064))
                if dest == "burner surface" and end[1] < 0:
                    high = max(high, 1.23)
                move = transfer(arm, link, grip, rotation, end, rotation, high, gap)
                if move:
                    yield arm, dict(**move, relation=relation, container=site)

    return single_transfer(env, sample)


def _approaches(arm, link, item, dest, *, crowded=False):
    yield from _grasps(arm, link, item, crowded=crowded)
    if "bowl" in item and dest == "cabinet surface":
        from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

        # The open upper drawer can block the forearm during a vertical
        # approach. Test the same rim contacts from outside the cabinet.
        for angle in (0.18, 0.35):
            tilt = Rotation.from_euler("x", angle).as_matrix()
            for offset, rotation, gap in _grasps(arm, link, item):
                yield offset, tilt @ rotation, gap
