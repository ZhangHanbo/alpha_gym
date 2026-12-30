"""Public side and wrist camera estimates of orange jars and packing stations."""

from __future__ import annotations

import numpy as np

from . import kitchen_rgb
from .mobile_kitchen import _points
from .restock_order import BINS, CLEAR_POSITION, ITEMS, JAR_SITE_RAISE_M, STATIONS, route

LAYOUT = "supply row, packing stations and white squares"


def _pixels(obs):
    xyz, pixels = [], []
    for side in ("left", "right"):
        camera = obs["cameras"]["robot0_agentview_" + side]
        depth = np.asarray(camera["depth"])
        valid = (depth > 0) & (depth < 3) & np.asarray(camera.get("depth_valid", True), dtype=bool)
        xyz.append(_points(camera, obs["proprioception"]))
        pixels.append(np.asarray(camera["rgb"], dtype=float)[valid])
    points = np.vstack(xyz)
    x, y, z = points.T
    area = (x > 0.12) & (x < 0.68) & (abs(y) < 0.46) & (z > 0.22) & (z < 0.4)
    return points[area], np.vstack(pixels)[area]


def _clusters(points, eps):
    """Voxelization bounds neighborhood memory even for a constant depth map."""
    from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    if len(points) < 8:
        return
    cells, inverse = np.unique(np.rint(points / 0.002), axis=0, return_inverse=True)
    tree = cKDTree(cells * 0.002)
    graph = tree.sparse_distance_matrix(tree, eps, output_type="coo_matrix")
    n, labels = connected_components(graph, directed=False)
    regions = labels[inverse.reshape(-1)]
    for i in np.flatnonzero(np.bincount(regions, minlength=n) >= 8):
        yield points[regions == i]


def _white_bins(colors, candidates):
    """Match three observed pads against the columns of the two visible color rows."""
    bins: dict[str, np.ndarray] = {}
    for name, first, second in zip(BINS, ("red", "green", "blue"), ("purple", "cyan", "yellow"), strict=True):
        # Predict only a search window. The returned position must come
        # from a distinct, visible white cluster, even on a white counter.
        gap = colors[second] - colors[first]
        if not 0.08 <= np.linalg.norm(gap[:2]) <= 0.14:
            raise ValueError("invalid_station_spacing")
        predicted = colors[second] + gap
        matches = [p for p in candidates if np.linalg.norm(p[:2] - predicted[:2]) < 0.032]
        if len(matches) != 1 or any(np.linalg.norm(matches[0] - p) < 0.06 for p in bins.values()):
            raise ValueError("ambiguous_station_white")
        bins[name] = matches[0]
    return bins


def _stations(points, rgb):
    result: dict[str, np.ndarray] = {}
    for bits, name in enumerate(("red", "green", "yellow", "blue", "purple", "cyan", "white"), 1):
        channel = (np.array([1, 2, 4]) & bits) > 0
        bright = rgb[:, channel].min(-1)
        mask = (bright > 75) & (bright > rgb[:, channel].max(-1) * 0.8)
        if bits == 7:
            mask &= (bright > 180) & (np.ptp(rgb, axis=-1) < 20)
            # Porcelain and counter edges may also appear white. The bins
            # must lie on the same observed plane as the six colored pads.
            plane = np.median([p[2] for p in result.values()])
            mask &= np.abs(points[:, 2] - plane) < 0.008
        else:
            mask &= rgb[:, ~channel].max(-1) < bright * 0.22
        matches = []
        for group in _clusters(points[mask], 0.016):
            if len(group) < 24:
                continue
            # A few illuminated table-edge pixels may touch a white region.
            # Trim both tails before fitting opposite sides of a square.
            low, high = np.quantile(group, (0.02, 0.98), axis=0)
            extent = high - low
            if extent[2] > 0.006 or extent[:2].min() < 0.053 or extent[:2].max() > 0.108:
                continue
            matches.append((low + high) * 0.5)
        if bits == 7:
            result.update(_white_bins(result, matches))
        elif len(matches) != 1:
            raise ValueError("ambiguous_station_" + name)
        else:
            result[name] = matches[0]
    if np.ptp(np.array(list(result.values()))[:, 2]) > 0.008:
        raise ValueError("inconsistent_station_plane")
    return result


def _jars(points, rgb):
    r, g, b = rgb.T
    mask = (r > 75) & (g < r * 0.52) & (g > r * 0.22) & (b < r * 0.2)
    for group in _clusters(points[mask], 0.012):
        # Both side views see the top and only part of the cylindrical wall.
        top = group[group[:, 2] > group[:, 2].max() - 0.004]
        if (
            len(top) >= 8
            and 0.023 < np.ptp(top[:, :2], axis=0).max() < 0.052
            and 0.022 < np.ptp(group, axis=0)[2] < 0.074
        ):
            yield (top.min(0) + top.max(0)) * 0.5 - [0, 0, 0.031]


def _wrist_stations(obs):
    """Fit the same nine stations in a measured overhead view of the board."""
    points, image = kitchen_rgb.wrist_plane(obs, kitchen_rgb._STATIONS)
    x, y, _ = points.transpose(2, 0, 1)
    v = np.arange(256)[:, None]
    # Mask the gripper and the outskirts of the work surface. The wrist
    # spotlight brightens secondary channels on the saturated color pads.
    ok = (v >= 34) & (v < 211) & (x > 0.12) & (x < 0.62) & (abs(y) < 0.45)
    pixels = image[ok].astype(float)
    peak = pixels.max(1, keepdims=True)
    colors = np.where((peak > 185) & (pixels > peak * 0.80), pixels, 0.0)
    return _stations(points[ok], colors)


def _wrist_jars(obs):
    """Require an orange lid of the correct metric diameter, visible through the center."""
    points, image = kitchen_rgb.wrist_plane(obs, kitchen_rgb._LID)
    r, g, b = image.astype(float).transpose(2, 0, 1)
    good = (r > 220) & (g > 0.26 * r) & (g < 0.72 * r) & (b < 0.5 * g)
    for group in _clusters(points[good], 0.006):
        if len(group) < 18:
            continue
        low, high = np.quantile(group, (0.01, 0.99), axis=0)
        extent = (high - low)[:2]
        if not (0.030 < min(extent) and max(extent) < 0.048 and max(extent) < 1.24 * min(extent)):
            continue
        center = (low + high) * 0.5
        radii = np.linalg.norm((group - center)[:, :2], axis=1)
        if 0.018 < np.quantile(radii, 0.97) < 0.023 and 0.14 < np.mean(radii < 0.011) < 0.46:
            yield center - [0, 0, 0.031]


def valid_scan(point):
    return (
        isinstance(point, list)
        and len(point) == 3
        and all(type(v) in (float, int) for v in point)
        and 0.19 < point[0] < 0.45
        and abs(point[1]) < 0.38
        and 0.50 < point[2] < 0.58
    )


def valid_hint(receipt):
    return (
        set(receipt) == {"status", "reason", "viewpoint"}
        and receipt["status"] == "uncertain"
        and receipt["reason"] in tuple("ambiguous_station_" + name for name in (*STATIONS, "white"))
        and valid_scan(receipt["viewpoint"])
    )


def _viewpoint(jars):
    """Request a single raised scan only when the supply row anchors a safe search region."""
    if np.ptp(jars, axis=0)[1] > 0.045 or np.ptp(jars, axis=0)[2] > 0.012:
        return None
    point = np.mean(jars, axis=0) + [-0.055, 0.206, 0.230]
    return point if valid_scan(point.tolist()) else None


class PackingMap:
    def __init__(self):
        self.places = {}
        self.scan = None

    def _layout(self, obs, jars, markers):
        if len(jars) != 3 or min(np.diff([p[0] for p in jars])) < 0.075:
            raise ValueError("unclear_supply_order")
        method = "side"
        try:
            marks = markers()
        except ValueError as exc:
            if not str(exc).startswith("ambiguous_station_"):
                raise
            if self.scan is None:
                self.scan = _viewpoint(jars)
                if self.scan is None:
                    raise
                return dict(status="uncertain", reason=str(exc), viewpoint=self.scan.tolist())
            measured = np.asarray(obs["proprioception"]["end_effector_position_relative"])
            if measured.shape != (3,) or not np.linalg.norm(measured - self.scan) < 0.009:
                raise ValueError("scan_pose_not_reached") from exc
            marks = _wrist_stations(obs)
            method = "wrist"
        marks.update(zip(ITEMS, jars, strict=True))
        self.places = marks
        return dict(
            status="success",
            frame="robot_base",
            method=method,
            stations={s: p.tolist() for s, p in marks.items()},
        )

    def locate(self, obs, query):
        try:
            if all(set(v) == {"rgb"} for v in obs["cameras"].values()):
                views = kitchen_rgb.images(obs["cameras"])
                jars = sorted(kitchen_rgb.jars(views), key=lambda p: p[0])
                if query == LAYOUT:
                    return self._layout(obs, jars, lambda: kitchen_rgb.markers(views))
            else:
                points, rgb = _pixels(obs)
                jars = sorted(_jars(points, rgb), key=lambda p: p[0])
                if query == LAYOUT:
                    return self._layout(obs, jars, lambda: _stations(points, rgb))
            if query not in self.places:
                raise ValueError("unknown_station")
            center = self.places[query][:2]
            found = [p for p in jars if np.linalg.norm(p[:2] - center) < 0.032]
            method = "side"
            if not found:
                # A missing side view is not evidence of loss. Never discard
                # competing side detections to force a successful handoff.
                found = [p for p in _wrist_jars(obs) if np.linalg.norm(p[:2] - center) < 0.032]
                method = "wrist"
            if len(found) != 1:
                raise ValueError("missing_or_ambiguous_jar")
            return dict(status="success", frame="robot_base", position=found[0].tolist(), method=method)
        except (KeyError, ValueError, np.linalg.LinAlgError) as exc:
            return dict(status="uncertain", reason=str(exc))

    def carry(self, ctx, object, target):
        source = next((s for item, s, t in route() if f"{item} jar from {s}" == object and target == t), None)
        if source is None or target not in self.places:
            return dict(status="refused", reason="invalid_transfer")
        current = ctx.call("locate", query=source)
        if current["status"] != "success":
            return current
        pick = current["position"]
        place = self.places[target]
        high = max(pick[2], place[2]) + 0.073
        for stage, xy, height, closed, steps, hold in (
            ("approach", pick, high, False, 72, False),
            ("align", pick, pick[2] + 0.03, False, 40, False),
            ("descend", pick, pick[2], False, 28, False),
            ("grasp", pick, pick[2], True, 17, True),
            ("lift", pick, high, True, 50, False),
            ("transport", place, high, True, 58, False),
            ("lower", place, place[2] + 0.036, True, 40, False),
            ("release", place, place[2] + 0.036, False, 15, True),
            ("retreat", place, high, False, 40, False),
        ):
            xyz = [float(xy[0]), float(xy[1]), float(height + JAR_SITE_RAISE_M)]
            result = ctx.call(
                "move_to_pose", position=xyz, yaw=0.0, pitch=0.0, closed=closed, steps=steps, settle=hold
            )
            if result["status"] != "success":
                return dict(result, stage=stage)
            if stage in ("lift", "transport", "lower") and result["gripper_width_m"] < 0.018:
                return dict(status="failed", reason="grasp_lost", stage=stage)
        after = ctx.call("locate", query=target)
        if after["status"] != "success":
            return after
        return dict(
            status="success", station=target, offset_m=np.subtract(after["position"][:2], place[:2]).tolist()
        )


def pack(ctx):
    result = ctx.call("locate", query=LAYOUT)
    if valid_hint(result):
        view = ctx.call(
            "move_to_pose", position=result["viewpoint"], yaw=0.0, pitch=0.0, closed=True, steps=76
        )
        if view["status"] != "success":
            return view["status"]
        result = ctx.call("locate", query=LAYOUT)
    if result["status"] != "success":
        return result["status"]
    for item, source, target in route():
        result = ctx.call("carry", object=f"{item} jar from {source}", target=target)
        if result["status"] != "success":
            return result["status"]
    home = ctx.call("move_to_pose", position=list(CLEAR_POSITION), yaw=0.0, pitch=0.0, closed=True, steps=65)
    if home["status"] != "success":
        return home["status"]
    return ctx.call("close")["status"]
