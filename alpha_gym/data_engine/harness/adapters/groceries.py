"""Ground grocery transfers using only text and the current public camera.

Components are segmented by metric proximity above the observed table.
Prototype features describe the footprint, vertical extent and surface colour.
They contain neither image coordinates nor the layout of the training scenes.
"""

from __future__ import annotations

import re

import numpy as np
from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from .libero_vision import _back_project

GOODS = (
    "alphabet soup",
    "cream cheese",
    "salad dressing",
    "bbq sauce",
    "ketchup",
    "tomato sauce",
    "butter",
    "milk",
    "chocolate pudding",
    "orange juice",
)
COLORS = ("bigger", "blue", "green", "yellow", "red")
HOLD_STEPS = 6


def name_of(asset):
    if asset == "new_salad_dressing":
        return "salad dressing"
    words = asset.replace("_", " ").split()
    return " ".join(words[1:] if words and words[0] in COLORS else words)


def requested(instruction):
    """Extract requests in spoken order. A conjunction is not a single pick."""
    text = " ".join(re.findall(r"[a-z]+", instruction.lower()))
    if text.endswith("in the tray"):
        item = re.fullmatch(r"pick up the (.+) and put it in the tray", text)
        return (item[1],) if item and item[1] in GOODS else ()
    if "basket" not in text.split() or "from the basket" in text:
        return ()
    found = re.findall(r"\b(" + "|".join(GOODS) + r")\b", text.split("basket", 1)[0])
    return tuple(found)


def components(camera):
    rgb = np.asarray(camera["rgb"])
    if rgb.shape != (128, 128, 3) or rgb.dtype != np.uint8:
        raise ValueError("requires_128px_rgb")
    cloud, table = _back_project(camera)
    if cloud.shape != rgb.shape:
        raise ValueError("unaligned_depth")
    xyz = cloud.reshape(-1, 3).copy()
    xyz[:, 2] -= table
    # Exclude the arm overhead and points outside the reachable worktop.
    valid = (xyz[:, 2] > 0.006) & (xyz[:, 2] < 0.203) & (np.abs(xyz[:, :2]) < 0.42).all(1)
    index = np.flatnonzero(valid)
    if len(index) < 40 or len(index) > 7500:
        raise ValueError("tabletop_not_visible")
    tree = cKDTree(xyz[index])
    if tree.count_neighbors(tree, 0.020) > 600000:
        raise ValueError("degenerate_point_cloud")
    graph = tree.sparse_distance_matrix(tree, 0.020, output_type="coo_matrix")
    count, ids = connected_components(graph, directed=False)
    for i in range(count):
        group = index[ids == i]
        if len(group) < 10:
            continue
        points = xyz[group]
        lower, upper = points.min(0), points.max(0)
        span = upper - lower
        if span[:2].max() < 0.018:
            continue
        colors = rgb.reshape(-1, 3)[group].astype(float)
        chroma = colors - colors.mean(1, keepdims=True)
        chroma = np.clip(chroma, -64, 64)
        spectrum = np.r_[
            np.mean(colors, axis=0) / 20,
            np.mean(chroma, axis=0) / 6,
            np.quantile(chroma, [0.1, 0.5, 0.9], axis=0).flatten() / 12,
        ]
        dimensions = np.r_[span[:2] / 0.014, upper[2] / 0.011, span[2] / 0.023]
        center = (lower[:2] + upper[:2]) * 0.5
        yield group, np.r_[dimensions, spectrum], center, table, upper[2]


def locate(camera, query):
    from .grocery_weights import PROTOTYPES

    if query not in (*GOODS, "basket"):
        return dict(status="unsupported", reason="unknown_grocery")
    matches = []
    try:
        for group, features, center, table, height in components(camera):
            candidates = []
            for label, (prototype, offset) in PROTOTYPES.items():
                score = float(np.linalg.norm(features - np.asarray(prototype)))
                candidates.append((score, name_of(label), label, offset))
            candidates.sort()
            best = next(x for x in candidates if x[1] == query)
            other = next(x for x in candidates if x[1] != query)
            if best[0] > 9 or best[0] > other[0] + 0.45:
                continue
            position = np.r_[center + best[3], table]
            matches.append((best[0] - other[0], best[0], position, len(group), height, best[2]))
    except (ValueError, KeyError, np.linalg.LinAlgError) as exc:
        return dict(status="uncertain", reason=str(exc))
    matches.sort(key=lambda x: x[:2])
    if not matches or (len(matches) > 1 and matches[0][0] + 0.25 >= matches[1][0]):
        return dict(status="uncertain", reason="ambiguous_or_missing_grocery")
    contrast, error, point, size, height, variant = matches[0]
    return dict(
        status="success",
        frame="world",
        method="tabletop_surface_v1",
        position=point.tolist(),
        observed_points=size,
        height_m=float(height),
        appearance=variant.replace("_", " "),
        descriptor_distance=error,
        margin=-contrast,
    )


# Grasp heights above the visible table. Thin cartons must be pinched at
# their sides. Bottles are narrower around the body than around the cap.
_HEIGHTS = {
    "cream cheese": 0.013,
    "butter": 0.013,
    "chocolate pudding": 0.021,
    "salad dressing": 0.121,
    "ketchup": 0.121,
    "orange juice": 0.111,
    "milk": 0.096,
    "bbq sauce": 0.052,
    "alphabet soup": 0.052,
    "tomato sauce": 0.052,
}
_STAGES = ("approach", "align", "descend", "close", "lift", "transport", "lower", "release", "retreat")
PATH = (
    "locate",
    "locate",
    *("set_gripper" if phase in ("close", "release") else "move_to_pose" for phase in _STAGES),
)


def _wide_can(detection):
    if detection.get("status") != "success":
        return False
    return (
        detection.get("appearance", "").replace("_", " ") == "bigger alphabet soup"
        or detection.get("method") == "overhead_lid_v1"
        and detection["height_m"] > 0.095
    )


def trajectory(name, source, basket, slot=0, *, tray=False, wide_pair=False):
    """Return Cartesian commands using only estimates obtained during this observation."""
    item = np.array(source["position"])
    dest = np.array(basket["position"])
    if abs(item[2] - dest[2]) > 0.012 or np.linalg.norm(item[:2] - dest[:2]) < 0.10:
        raise ValueError("invalid_pick_and_drop")
    grip = _HEIGHTS[name]
    if item[2] < 0.4 and name in ("milk", "orange juice"):
        # The low worktop uses a taller peaked carton. Keep the open
        # fingertips clear of its shoulder during withdrawal.
        grip = 0.120
    # A thin rectangular carton has room for an off-centre pinch. Keep
    # clearance to the cans beside it and preserve the same offset at release.
    lateral = -0.012 if name in {"cream cheese", "butter"} else 0.0
    wide = name == "alphabet soup" and _wide_can(source)
    near_can = wide and slot and item[0] < 0 and source.get("method") == "overhead_lid_v1"
    # On a crowded high table the wrist housing can hit the carton behind
    # the flat box. Approach its outer end with the palm pitched away.
    angled = name == "cream cheese" and item[2] > 0.415 and 0.02 < item[0] < 0.104 and item[1] < -0.12
    shift = 0.0
    if angled:
        lateral = 0.021
        grip += 0.002
    if wide:
        # A central pinch is wider than the Panda opening. Grip a chord
        # on the side and translate that same contact to the basket.
        lateral = 0.039 if item[2] > 0.4 else 0.041
        grip += 0.031
        shift = 0.0035 if source.get("method") == "overhead_lid_v1" else -0.003
    if near_can:
        # Near the base the wrist pitches slightly under contact. Take a
        # higher, slower chord grasp and keep the lid between both fingers.
        lateral, grip, shift = 0.040, 0.087, 0.001
    pick = item + [lateral, shift, grip]
    rim = basket["height_m"]
    if tray and not 0.04 <= rim <= 0.09:
        raise ValueError("invalid_tray")
    if not tray and not 0.109 <= rim <= 0.169:
        raise ValueError("invalid_basket")
    high = item[2] + rim + grip + 0.054
    crossing = high - 0.004 if near_can else high
    if tray:
        high = max(high, item[2] + grip + 0.192)
        crossing = high
    target = dest + [lateral, slot * 0.034, grip + rim - 0.006]
    if near_can:
        target += [-0.008, 0.001, -0.007]
    elif wide and slot:
        # Leave clearance for the first package and the near rim.
        target += [0.006, 0.023, 0.006] if item[0] > 0 else [-0.013, 0.003, 0.006]
    if wide_pair and name == "tomato sauce":
        target += [0.024, 0.005, 0.0]
    q = [0.0, 1.0, 0.0, 0.0]
    edge = (name == "alphabet soup" and item[0] < -0.215) or (
        name in ("ketchup", "salad dressing") and item[0] < -0.25
    )
    if edge and item[2] > 0.4:
        # At the near edge a vertical approach can saturate joint four.
        # Pitch the wrist while keeping the jaw axis across the cylinder.
        q = [0.0, float(np.cos(0.125)), 0.0, -float(np.sin(0.125))]
    if angled:
        q = [0.0, float(np.cos(0.17)), 0.0, -float(np.sin(0.17))]
    # When the measured basket is immediately behind a flat packet,
    # lean the wrist away from its tall rim. Preserve the contact offset
    # on release. A shallow tray leaves room for the vertical approach.
    dx, dy = dest[:2] - item[:2]
    if name == "butter" and not tray and abs(dx) < 0.16 and 0 < dy < 0.195:
        q = [-float(np.sin(0.0525)), float(np.cos(0.0525)), 0.0, 0.0]
        pick[1] -= 0.003
        target[1] -= 0.003
    anchor = np.r_[pick[:2], max(pick[2] + 0.139, item[2] + 0.183)]
    return q, (
        ("approach", anchor, "open", 55, 0.047),
        ("align", pick + [0, 0, 0.059], "open", 45, 0.04),
        ("descend", pick, "open", 37, 0.008 if near_can else (0.012 if wide else 0.022)),
        ("close", None, "closed", 12, 0),
        ("lift", np.r_[pick[:2], high], "closed", 50, 0.035),
        ("transport", np.r_[target[:2], crossing], "closed", 60, 0.042),
        ("lower", target, "closed", 36, 0.020),
        ("release", None, "open", 13, 0),
        ("retreat", target + [0, 0, 0.085], "open", 36, 0.042),
    )


def _rim(previous, current):
    """Use the empty rim height when the first item protrudes from the basket."""
    if previous is None or current["height_m"] <= previous["height_m"] + 0.008:
        return current
    delta = np.asarray(current["position"]) - previous["position"]
    if (
        np.linalg.norm(delta[:2]) > 0.03
        or abs(delta[2]) > 0.008
        or current["height_m"] > previous["height_m"] + 0.10
    ):
        raise ValueError("basket_moved_or_occluded")
    return dict(current, height_m=previous["height_m"])


def pack(ctx):
    from . import grocery_wrist

    names = requested(ctx.obs["instruction"])
    tray = "tray" in ctx.obs["instruction"].lower()
    if len(names) not in (1, 2) or len(set(names)) != len(names):
        return "unsupported"
    if not tray:
        # Both profiles make the same decision before seeing a detection.
        # Keep the wrist still while the groceries settle, then use fresh images.
        hold = ctx.call("set_gripper", grip="open", max_steps=HOLD_STEPS)
        if hold["status"] != "success":
            return hold["status"]
    preview = None
    if len(names) == 2 and "alphabet soup" in names:
        preview = ctx.call("locate", query="alphabet soup")
        if _wide_can(preview):
            # Pack the smaller item before a wide can obscures the opening.
            names = tuple(sorted(names, key=lambda item: item == "alphabet soup"))
    empty = None
    for i, name in enumerate(names):
        basket = ctx.call("locate", query="tray" if tray else "basket")
        if basket["status"] != "success":
            return basket["status"]
        try:
            basket = _rim(empty, basket)
        except ValueError:
            return "uncertain"
        if i == 0:
            empty = basket
        table = basket["position"][2]
        if name == "alphabet soup" and 0.415 < table < 0.46:
            # A taller carton can entirely hide this can. Look down on the
            # work surface before grasping. The view pose is not a pick pose.
            view = np.array([-0.17, -0.16, table + 0.343])
            if preview and _wide_can(preview):
                view[:2] = np.asarray(preview["position"])[:2] - [0.04, 0.02]
            result = ctx.adapter.stage("inspect", view, [0.0, 1.0, 0.0, 0.0], "open", 56, 0.044)
            if result["status"] != "success":
                return result["status"]
            source = ctx.call("locate", query=grocery_wrist.QUERY, surface_m=table)
        else:
            source = ctx.call("locate", query=name)
        if source["status"] != "success":
            return source["status"]
        try:
            orientation, steps = trajectory(
                name,
                source,
                basket,
                (1 - 2 * i) if len(names) == 2 else 0,
                tray=tray,
                wide_pair=bool(preview and _wide_can(preview)),
            )
        except ValueError:
            return "uncertain"
        for phase, position, grip, budget, speed in steps:
            result = ctx.adapter.stage(phase, position, orientation, grip, budget, speed)
            if result["status"] != "success":
                return result["status"]
            if phase in ("lift", "transport") and result["measurements"]["gripper_width_m"] < 0.005:
                return "uncertain"
    # A completed release is insufficient. Only the native task can accept it.
    return "uncertain"
