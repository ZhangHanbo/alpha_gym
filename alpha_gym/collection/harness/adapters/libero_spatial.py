"""Disambiguate LIBERO objects from the requested relation and current calibrated camera only."""

from __future__ import annotations

import re

import numpy as np


def relation(instruction):
    text = " ".join(instruction.lower().replace("cookies", "cookie").split())
    if "bowl" not in text or "plate" not in text:
        return None
    if "at the back" in text or "at the front" in text:
        return "front" if "at the front" in text else "back"
    if "middle black bowl" in text:
        return "middle"
    if "between" in text:
        return "outside" if "not between" in text else "between"
    if "table center" in text:
        return "center"
    near = re.search(r"(?:next to|beside) (?:the )?(plate|ramekin|cookie)", text)
    if near:
        return "near_" + near[1]
    if "top drawer" in text or "top layer" in text:
        return "drawer"
    for obj in ("cookie", "ramekin", "stove", "cabinet"):
        if obj in text:
            return "on_" + obj
    return None


def _groups(points, radius):
    from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    if len(points) < 5:
        return
    tree = cKDTree(points)
    graph = tree.sparse_distance_matrix(tree, radius, output_type="coo_matrix")
    n, labels = connected_components(graph, directed=False)
    for i in range(n):
        group = points[labels == i]
        if len(group) >= 5:
            yield group


def rims(cloud, rgb, table):
    """Measure separate upper rims in 3D. Retain arc fits only when radius and radial residual agree."""
    z = cloud[..., 2] - table
    gray = (np.ptp(rgb, axis=-1) < 25) & (rgb.mean(axis=-1) > 48)
    points = cloud[gray & (z > 0.031) & (z < 0.445)]
    # Restrict the second pass to the small dish's rim height so
    # touching bowls cannot merge it with a taller component.
    yield from _fit(points, 0.022)
    yield from _fit(
        points[(points[:, 2] - table > 0.037) & (points[:, 2] - table < 0.044)], 0.019, small=True
    )


def _fit(points, eps, small=False):
    for group in _groups(points, eps):
        top = np.quantile(group[:, 2], 0.99)
        ring = group[group[:, 2] >= top - 0.006]
        if len(ring) < 6 or np.ptp(ring[:, :2], axis=0).max() < 0.048:
            continue
        xy = ring[:, :2]
        x, y, b = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))], np.sum(xy**2, axis=1), rcond=None)[0]
        radius = np.sqrt(max(0, b + x * x + y * y))
        residual = np.std(np.linalg.norm(xy - [x, y], axis=1))
        if small and not 0.038 < radius < 0.045:
            continue
        if 0.027 < radius < 0.064 and residual < 0.005:
            yield np.array([x, y, top]), radius, len(ring)


def _landmark(cloud, rgb, table, kind):
    z = cloud[..., 2] - table
    r, g, b = np.moveaxis(rgb, -1, 0)
    if kind == "cookie":
        mask = (r - g > 16) & (r - b > 27) & (r > 68) & (g < 102) & (z > 0.012) & (z < 0.026)
    elif kind == "plate":
        mask = (r - b > 6) & (r > 80) & (z > 0.006) & (z < 0.024)
    else:
        raise ValueError("unknown_landmark")
    candidates = []
    for group in _groups(cloud[mask], 0.019):
        xy = group[:, :2]
        width = np.ptp(xy, axis=0)
        if kind == "plate" and (width.min() < 0.09 or width.max() > 0.18):
            continue
        if kind == "cookie" and (width.min() < 0.026 or width.max() > 0.116):
            continue
        candidates.append((len(xy), (xy.max(0) + xy.min(0)) / 2))
    if not candidates:
        raise ValueError("reference_not_visible")
    return max(candidates, key=lambda a: a[0])[1]


def _rank(condition, cloud, rgb, table, candidates):
    bowls: list[tuple[np.ndarray, float, int]] = []
    for v in sorted(candidates, key=lambda v: -v[2]):
        if 0.046 <= v[1] <= 0.062 and all(np.linalg.norm(w[0] - v[0]) > 0.012 for w in bowls):
            bowls.append(v)
    if condition in {"between", "outside", "center"} or condition.startswith("near_"):
        bowls = [v for v in bowls if v[0][2] - table < 0.060]
    if not bowls:
        raise ValueError("requested_bowl_not_visible")
    if condition in {"front", "middle", "back"}:
        ordered = sorted((v for v in bowls if v[0][2] - table < 0.060), key=lambda v: v[0][0])
        if len(ordered) != 3 or min(np.diff([v[0][0] for v in ordered])) < 0.03:
            raise ValueError("ambiguous_bowl_order")
        # The three-bowl counter scene labels the positive-X side as front.
        return ordered[("back", "middle", "front").index(condition)]
    if condition == "center":
        # Estimate the work surface centre from its visible extent.
        xy = cloud[np.abs(cloud[..., 2] - table) < 0.003][:, :2]
        center = np.quantile(xy, [0.02, 0.98], axis=0).mean(0)
    elif condition in {"between", "outside", "near_ramekin"}:
        dishes = [v for v in candidates if v[1] < 0.046 and 0.037 < v[0][2] - table < 0.06]
        if not dishes:
            raise ValueError("ramekin_not_visible")
        center = max(dishes, key=lambda a: a[2])[0][:2]
        if condition != "near_ramekin":
            center = (center + _landmark(cloud, rgb, table, "plate")) / 2
    elif condition.startswith("near_"):
        center = _landmark(cloud, rgb, table, condition.removeprefix("near_"))
    else:
        # Relative height priors are for the bowl rim on each support, independent of placement.
        ranges = {
            "on_cookie": (0.060, 0.075),
            "on_ramekin": (0.104, 0.123),
            "on_stove": (0.075, 0.088),
            "drawer": (0.204, 0.226),
            "on_cabinet": (0.26, 0.295),
        }
        lo, hi = ranges[condition]
        selected = [v for v in bowls if lo < v[0][2] - table < hi]
        if len(selected) != 1:
            raise ValueError("ambiguous_support_relation")
        return selected[0]
    distances = np.array([np.linalg.norm(v[0][:2] - center) for v in bowls])
    indices = np.argsort(distances)
    if len(indices) > 1 and abs(distances[indices[1]] - distances[indices[0]]) < 0.024:
        raise ValueError("ambiguous_spatial_relation")
    if condition == "outside":
        if len(indices) < 2 or distances[indices[-1]] < 0.08:
            raise ValueError("second_bowl_not_visible")
        return bowls[int(indices[-1])]
    if distances[indices[0]] > 0.185 and not (
        condition.startswith("near_") and len(indices) >= 2 and distances[indices[0]] < 0.31
    ):
        raise ValueError("reference_too_far")
    return bowls[int(indices[0])]


def locate_bowl(camera, condition):
    from .libero_vision import _back_project

    try:
        cloud, table = _back_project(camera)
        rgb = np.asarray(camera["rgb"], dtype=float)
        if rgb.shape != cloud.shape:
            raise ValueError("unaligned_frame")
        candidates = list(rims(cloud, rgb, table))
        top, radius, count = _rank(condition, cloud, rgb, table, candidates)
    except (KeyError, ValueError, np.linalg.LinAlgError) as exc:
        return dict(status="uncertain", reason=str(exc))
    return dict(
        status="success",
        frame="world",
        method="spatial_rim",
        relation=condition,
        radius_m=radius,
        observed_points=count,
        position=(top - [0, 0, 0.008]).tolist(),
    )


# Relations with a calibrated target filter trained from masked RGB crops.
# No table poses, body IDs or task identifiers enter the runtime.
TABLE_RELATIONS = frozenset(
    {
        "between",
        "outside",
        "center",
        "near_plate",
        "near_cookie",
        "near_ramekin",
        "on_cookie",
        "on_cabinet",
        "on_stove",
        "on_ramekin",
        "drawer",
    }
)


def locate_rgb(camera, condition, query):
    """Regress a rim or landing height from a local RGB patch on the public camera."""
    from .libero_landmarks import locate

    if condition not in TABLE_RELATIONS or query not in ("bowl", "plate"):
        return dict(status="unsupported", reason="unknown_spatial_relation")
    # Never allow a depth channel to reach the monocular estimator.
    name = f"bowl {condition}" if query == "bowl" else "serving plate"
    result = locate({"rgb": camera["rgb"]}, name)
    if query == "plate" and (result["status"] != "success" or result["descriptor_distance"] > 22.0):
        # An elevated plate against the burner looks different from a
        # plate on wood. Require a unique projected rim in the image.
        from .libero_plate import locate as raised_plate

        found = raised_plate(camera["rgb"])
        if found is not None:
            return found
    if result["status"] != "success":
        return result
    if result["descriptor_distance"] > (37.0 if query == "bowl" else 22.0):
        return dict(status="uncertain", reason="weak_spatial_landmark")
    if query == "bowl":
        result["relation"] = condition
    return result
