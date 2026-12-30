"""Fit local RGB filters on the first two independent training pilots only."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from alpha_gym.data_engine.harness.adapters.libero_landmarks import WEIGHTS
from alpha_gym.data_engine.rua.dataset import file_hash
from alpha_gym.data_engine.tasks.upstream import references
from alpha_gym.data_engine.util import encode
from tools.rua.fit_grocery_rgb import _read


def counter_examples(item):
    """Regress visible support surfaces from local masks on training pilots."""
    bodies, sites = item["bodies"], item["sites"]
    task = item["row"]["case"]["task_id"].split("/")[0]
    if not (task.startswith("libero_goal") or task == "libero_90"):
        return
    for prefix, query, surface in (
        ("flat_stove", "burner surface", "cook_region"),
        ("yellow_stove", "burner surface", "cook_region"),
        ("wooden_cabinet", "cabinet surface", "top_side"),
        ("white_cabinet", "cabinet surface", "top_side"),
        ("yellow_cabinet", "cabinet surface", "top_side"),
        ("wooden_two_layer_shelf", "shelf surface", "top_side"),
        ("wine_rack", "rack surface", "top_region"),
        ("brown_rack", "rack surface", "top_region"),
    ):
        site = f"{prefix}_1_{surface}"
        if site in sites:
            ids = [b["id"] for n, b in bodies.items() if n.startswith(prefix + "_1_")]
            yield query, ids, sites[site]["position"], None
    for prefix, query in (
        ("wine_bottle", "wine bottle"),
        ("white_bottle", "wine bottle"),
        ("plate", "counter plate"),
        ("yellow_plate", "counter plate"),
        ("white_bowl", "white bowl"),
        ("cream_cheese", "cheese packet"),
        ("red_cream_cheese", "cheese packet"),
    ):
        body = bodies.get(f"{prefix}_1_main")
        if body and body["position"][2] > 0.84:
            yield query, [body["id"]], body["position"], None
    for prefix in ("akita_black_bowl", "bigger_akita_black_bowl"):
        bowls = [b for n, b in bodies.items() if n.startswith(prefix + "_") and n.endswith("_main")]
        if not bowls:
            continue
        qs: tuple[str, ...]
        if len(bowls) == 3:
            targets = sorted(bowls, key=lambda b: -b["position"][0])
            qs = ("front black bowl", "middle black bowl", "rear black bowl")
        elif len(bowls) == 2 and "wooden_tray_1_main" in bodies:
            targets = sorted(bowls, key=lambda b: b["position"][1])
            qs = ("left serving bowl", "right serving bowl")
        elif len(bowls) == 1 and 0.84 < bowls[0]["position"][2] < 0.93:
            targets = bowls
            qs = ("counter bowl",)
        else:
            continue
        for q, b in zip(qs, targets, strict=True):
            yield q, [b["id"]], b["position"], None


def spatial_examples(item):
    from alpha_gym.data_engine.harness.adapters.libero_spatial import relation
    from alpha_gym.data_engine.planning.goals import ground
    from alpha_gym.data_engine.tasks.upstream import definition

    if not item["row"]["case"]["task_id"].startswith("libero_spatial"):
        return
    cond = relation(item["instruction"])
    _, (_, obj, dst) = ground(definition(item["row"]["task_ref"])["problem"])
    source = item["bodies"][obj + "_main"]
    target = item["bodies"][dst + "_main"]
    yield "bowl " + cond, [source["id"]], np.array(source["position"]) + [0, 0, 0.046], None
    yield "serving plate", [target["id"]], np.array(target["position"]) + [0, 0, 0.012], None


def drawer_examples(item):
    """Supervision is local to the moving drawer or the visible payload."""
    bodies = item["bodies"]
    if "drawer" not in item["instruction"].lower():
        return
    for name, cabinet in bodies.items():
        if not name.endswith("cabinet_1_base"):
            continue
        stem = name.removesuffix("_base") + "_cabinet"
        for layer in ("top", "bottom"):
            member = bodies.get(stem + "_" + layer)
            if member is None:
                continue
            opening = np.asarray(member["position"]) - cabinet["position"]
            length = np.linalg.norm(opening[:2])
            if length < 0.01 and layer == "top":
                # Isolate the outer edge of a flush drawer. The mounting side
                # is determined locally, independent of the task identifier.
                center = np.asarray(member["position"])
                handle = max(member["geoms"].values(), key=lambda g: abs(g["position"][1] - center[1]))
                offset = np.asarray(handle["position"]) - center
                if abs(offset[1]) > 0.09 and abs(offset[0]) < 0.02:
                    yield (
                        "flush top drawer",
                        [member["id"]],
                        handle["position"],
                        np.array([0.0, -np.sign(offset[1]), 0.0]),
                    )
                continue
            if length < 0.065 or abs(opening[1]) < 0.97 * length:
                continue
            normal = np.r_[opening[:2], 0.0] / length
            handle = max(member["geoms"].values(), key=lambda g: np.dot(g["position"], normal))
            yield f"extended {layer} drawer", [member["id"]], handle["position"], -normal
    labels = {
        "butter_1_main": "front butter",
        "butter_2_main": "rear butter",
        "chocolate_pudding_1_main": "drawer pudding",
        "wine_bottle_1_main": "drawer wine",
        "ketchup_1_main": "drawer ketchup",
        "cream_cheese_1_main": "drawer cheese",
        "akita_black_bowl_1_main": "drawer bowl",
        "black_bowl_1_main": "drawer bowl",
    }
    for name, query in labels.items():
        if name in bodies:
            b = bodies[name]
            yield query, [b["id"]], b["position"], None


def cookware_examples(item):
    bodies = item["bodies"]
    pots = [b for n, b in bodies.items() if "moka_pot_" in n and n.endswith("_main")]
    if len(pots) == 1:
        yield "moka pot", [pots[0]["id"]], pots[0]["position"], None
    elif len(pots) == 2:
        for side, pot in zip(("left", "right"), sorted(pots, key=lambda p: p["position"][1]), strict=True):
            yield side + " moka pot", [pot["id"]], pot["position"], None
    pan = bodies.get("chefmate_8_frypan_1_main")
    if pan:
        handle = next(g for g in pan["geoms"].values() if g["name"].endswith("_g1"))
        delta = np.subtract(handle["position"], pan["position"])
        yield "frying pan", [pan["id"]], pan["position"], delta / np.linalg.norm(delta)
    shelf = bodies.get("wooden_two_layer_shelf_1_main")
    if shelf:
        rotation = np.asarray(shelf["rotation"]).reshape(3, 3)
        top = item["sites"]["wooden_two_layer_shelf_1_top_side"]
        yield "two level shelf", [shelf["id"]], top["position"], rotation[:, 1]


def appliance_examples(item):
    bodies = item["bodies"]
    front = bodies.get("microwave_1_main")
    if front:
        rotation = np.asarray(front["rotation"]).reshape(3, 3)
        yield "microwave housing", [front["id"]], front["position"], rotation[:, 1]
        door = bodies["microwave_1_microdoorroot"]
        hinge = np.array(door["position"])
        pose = np.asarray(door["rotation"]).reshape(3, 3)
        handle = hinge + pose @ [0.2375, -0.054, 0]
        yield "microwave door", [door["id"]], handle, pose[:, 0]
    if "black_bowl_1_main" in bodies and "desk_caddy_1_main" in bodies:
        bowl = bodies["black_bowl_1_main"]
        yield "black desk bowl", [bowl["id"]], bowl["position"], None
    for idx, side in ((1, "right"), (2, "left")):
        book = bodies.get(f"yellow_book_{idx}_main")
        if not book:
            continue
        (surface,) = book["geoms"].values()
        rotation = np.asarray(surface["rotation"]).reshape(3, 3)
        if abs(rotation[2, 2]) < 0.98:
            continue
        axis = rotation[:, 0]
        yield f"{side} yellow book", [book["id"]], surface["position"], axis if axis[1] >= 0 else -axis


def examples(item):
    yield from appliance_examples(item)
    yield from cookware_examples(item)
    yield from drawer_examples(item)
    yield from spatial_examples(item)
    yield from counter_examples(item)
    bodies = item["bodies"]
    cups = {
        "red_coffee_mug_1_main": "red mug",
        "white_yellow_mug_1_main": "yellow and white mug",
        "porcelain_mug_1_main": "white mug",
    }
    if bodies.keys() & cups.keys():
        for name, query in {
            **cups,
            "chocolate_pudding_1_main": "pudding pack",
            "green_chocolate_pudding_1_main": "pudding pack",
        }.items():
            if name in bodies:
                body = bodies[name]
                yield query, [body["id"]], body["position"], None
        for prefix in ("plate", "yellow_plate"):
            first, second = [bodies.get(f"{prefix}_{n}_main") for n in (1, 2)]
            if first and second:
                pair = sorted((first, second), key=lambda body: body["position"][1])
                for query, body in zip(("left dessert plate", "right dessert plate"), pair, strict=True):
                    yield query, [body["id"]], body["position"], None
            elif first:
                yield "dessert plate", [first["id"]], first["position"], None
    for prefix in ("flat_stove_1", "yellow_stove_1"):
        if prefix + "_button" not in bodies:
            continue
        knob = bodies[prefix + "_button"]
        ids = [body["id"] for name, body in bodies.items() if name.startswith(prefix + "_")]
        rotation = np.array(knob["rotation"]).reshape(3, 3)
        yield "stove knob", ids, knob["position"], -rotation[:, 1]
    for key, query in (
        ("wooden_tray_1_main", "tray"),
        ("desk_caddy_1_main", "desk caddy"),
    ):
        if key in bodies:
            yield query, [bodies[key]["id"]], bodies[key]["position"], None
    if "black_book_1_main" in bodies:
        body = bodies["black_book_1_main"]
        (surface,) = body["geoms"].values()
        axis = np.asarray(surface["rotation"]).reshape(3, 3)[:, 0]
        yield "black book", [body["id"]], surface["position"], axis if axis[1] >= 0 else -axis


def _plane(observation, z):
    """Collapse an offline camera and support height to a planar image regression.

    Store neither per-episode extrinsics nor the absolute image coordinate of
    any object. Homogeneous input coordinates are zero-based pixel centres.
    """
    k = observation["intrinsics"]
    p = observation["extrinsics"]
    rays = p[:3, :3] @ np.linalg.inv(k) @ np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]])
    plane = rays * (z - p[2, 3]) + np.outer(p[:3, 3], rays[2])
    plane[2] = rays[2]
    return (plane / plane[2, 2]).round(10).tolist()


def fit(root, output):
    classes = defaultdict(list)
    arrays: dict[str, np.ndarray] = {}
    unique = set()
    for ref in references("libero_classic") + references("libero_pro"):
        for i in range(2):
            item, obs = _read(root / ref / str(i), ref, i)
            for name, ids, position, direction in examples(item):
                mask = np.isin(obs["labels"], ids).astype("u1")
                # This small carton may project to fewer than 90 pixels
                # even when its entire front face is visible.
                if mask.sum() < (
                    38
                    if name.startswith("drawer ")
                    or name.endswith(" butter")
                    or name in ("pudding pack", "cheese packet", "wine bottle", "white bowl")
                    else 90
                ):
                    continue
                # Retain the silhouette and colour immediately surrounding it.
                mask = cv2.dilate(mask, np.ones((3, 3), "u1"))
                y, x = np.nonzero(mask)
                box = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
                alpha = mask[box]
                kernel = np.dstack([obs["rgb"][box] * alpha[:, :, None], alpha])
                pos = np.array(position)
                projected = obs["intrinsics"] @ np.linalg.solve(obs["extrinsics"], np.r_[pos, 1.0])[:3]
                offset = projected[:2] / projected[2] - 0.5 - [x.min(), y.min()]
                identity = (name, kernel.shape, kernel.tobytes())
                if identity in unique:
                    continue
                unique.add(identity)
                entry = dict(
                    plane=_plane(obs, pos[2]),
                    filter=f"k{len(arrays)}",
                    height=round(float(pos[2]), 6),
                    offset=offset.round(5).tolist(),
                )
                if direction is not None:
                    entry["direction"] = direction.round(6).tolist()
                if name == "counter bowl":
                    body = next(v for v in item["bodies"].values() if v["id"] == ids[0])
                    points = np.asarray([g["position"] for g in body["geoms"].values()]) - pos
                    rim = points[points[:, 2] > points[:, 2].max() - 0.004]
                    entry["radius_m"] = round(float(np.median(np.linalg.norm(rim[:, :2], axis=1))), 4)
                arrays[entry["filter"]] = kernel
                classes[name].append(entry)
    if not classes:
        raise ValueError("No visible training landmarks")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, metadata=encode(dict(classes=classes)), **arrays)
    return dict(
        classes={key: len(items) for key, items in classes.items()},
        sha256=file_hash(output),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, default=WEIGHTS)
    options = parser.parse_args()
    print(encode(fit(options.root, options.output)))
