"""Recognize a row of stove controls in public robot-frame RGB-D views."""

from __future__ import annotations

import numpy as np

from .kitchen_dials import register
from .mobile_kitchen import _points

# Lateral spacings distinguish split panels (clock in the middle) from
# continuous banks (clock and thermostat at the right). Rows run left to right.
BURNERS = ("front left", "rear left", "rear right", "front right")
CENTRAL = ("front center", "rear center", "center")
_LAYOUTS = (
    ((0, 0.098, 0.196, 0.447, 0.545, 0.643), (0, 1, 4, 5)),
    ((0, 0.107, 0.214, 0.321, 0.441, 0.548), (0, 1, 2, 3)),
    ((0, 0.108, 0.216, 0.346, 0.447, 0.546), (0, 1, 2, 3)),
)


def _front(camera, proprio, working):
    """Project only valid on-board samples. Neither masks nor world extrinsics are accepted."""
    if camera.get("frame") not in ("base", "robot_base"):
        raise ValueError("onboard_depth_required")
    rgb, depth = np.asarray(camera["rgb"]), np.asarray(camera["depth"])
    if rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8:
        raise ValueError("unaligned_rgb")
    dark = np.max(rgb, axis=2) < 85
    valid = np.asarray(camera.get("depth_valid", np.ones(depth.shape, bool)))
    if valid.shape != depth.shape or valid.dtype != np.bool_:
        raise ValueError("unaligned_depth")
    points = _points(dict(camera, depth_valid=dark & valid), proprio)
    x, y, z = points.T
    region = (
        (x > 0.42) & (x < 0.71) & (abs(y + 0.30) < 0.13)
        if working
        else ((x > 0.085) & (x < 0.282) & (abs(y) < 0.53))
    )
    return points[region & (z > 0.055) & (z < 0.150)]


def _clusters(points, radius):
    from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    if not 22 <= len(points) <= 3600:
        return
    tree = cKDTree(points)
    # Count without materializing edges. A collapsed point cloud can otherwise
    # allocate a dense 3600 by 3600 adjacency matrix before it is discarded.
    if tree.count_neighbors(tree, radius) > 360_000:
        return
    graph = tree.sparse_distance_matrix(tree, radius, output_type="coo_matrix")
    count, labels = connected_components(graph, directed=False)
    for k in range(count):
        component = points[labels == k]
        if not 22 <= len(component) <= 220:
            continue
        yield np.quantile(component, [0.02, 0.98], axis=0)


def _components(points):
    """Find protruding round dials. A flat dark display is not a knob."""
    for low, high in _clusters(points, 0.013):
        depth, width, rise = high - low
        if not (0.010 < depth < 0.042 and 0.024 < width < 0.067 and 0.016 < rise < 0.067):
            continue
        if not (0.098 < high[2] < 0.208 or 0.32 < high[2] < 0.54):
            continue
        yield np.array([low[0], (low[1] + high[1]) / 2, high[2], width])


def _top(cloud, burner, working):
    """Look for raised dials along the leading edge of a horizontal cooktop."""
    x, y, z = cloud.T
    near = (
        ((x > 0.43) & (x < 0.61) & (abs(y + 0.30) < 0.08))
        if working
        else ((x > 0.154) & (x < 0.48) & (abs(y) < 0.55))
    )
    samples = cloud[near & (z > 0.226) & (z < 0.263)]
    row = []
    for lo, hi in _clusters(samples, 0.01):
        length, width, rise = hi - lo
        if (
            0.019 < length < 0.050
            and 0.016 < width < 0.050
            and 0.234 < hi[2] < 0.257
            and 0.006 < rise < 0.033
        ):
            row.append([*(lo[:2] + hi[:2]) * 0.5, hi[2], width])
    if working:
        row = [q for q in row if abs(q[1] + 0.30) < 0.05]
        if len(row) != 1:
            return None
        dial = np.array(row[0])
    else:
        dial = register(np.asarray(row), burner, horizontal=True)
    if dial is None:
        return None
    return dial[:3]


def _match(row, burner, *, layouts=_LAYOUTS):
    """Require a unique match to the dial pattern, allowing for arm occlusion."""
    if burner not in BURNERS or not 4 <= len(row) <= 10:
        raise ValueError("incomplete_knob_row")
    fits = []
    for template, ids in layouts:
        spans = np.asarray(template)
        for anchor in row:
            for offset in spans:
                expected = anchor[1] + offset - spans
                delta = abs(row[:, 1, None] - expected)
                idx = np.argmin(delta, axis=0)
                matched = (np.min(delta, axis=0) < 0.012) & (abs(row[idx, 0] - anchor[0]) < 0.009)
                if matched.sum() < 4:
                    continue
                fitted = row[idx[matched]]
                origin = np.median(fitted[:, 1] + spans[matched])
                residual = np.max(abs(fitted[:, 1] + spans[matched] - origin))
                if residual > (0.011 if len(fitted) >= 5 else 0.008) or np.ptp(fitted[:, 2]) > 0.009:
                    continue
                which = ids[BURNERS.index(burner)]
                if (
                    not matched[which]
                    and matched.sum() < 5
                    and not (matched[:3].sum() == matched[3:].sum() == 2 and spans[3] - spans[2] > 0.20)
                ):
                    continue
                center = np.median(fitted, axis=0)
                center[1] = origin - spans[which]
                fits.append((int(matched.sum()), float(residual), center))
    if not fits:
        raise ValueError("unknown_knob_layout")
    fits.sort(key=lambda f: (-f[0], f[1]))
    support, error, best = fits[0]
    for count, residual, point in fits[1:]:
        if count == support and residual < error + 0.003 and np.linalg.norm(point[:3] - best[:3]) > 0.021:
            raise ValueError("ambiguous_knob_layout")
    return best


def _even_bank(row, burner):
    """Fit a bank of six or eight controls with the outer two dials on each side."""
    if not 4 <= len(row) <= 8:
        raise ValueError("incomplete_knob_row")
    row = row[np.argsort(-row[:, 1])]
    if np.ptp(row[:, 0]) > 0.011 or np.ptp(row[:, 2]) > 0.010:
        raise ValueError("inconsistent_knob_plane")
    gaps = -np.diff(row[:, 1])
    spacing = float(np.median(gaps))
    if not 0.084 < spacing < 0.144:
        raise ValueError("inconsistent_knob_spacing")
    units = np.rint(gaps / spacing).astype(int)
    if not (np.isin(units, [1, 2, 3]).all() and np.max(abs(gaps - units * spacing)) < 0.016):
        raise ValueError("inconsistent_knob_spacing")
    split = len(row) == 8 and units.tolist() == [1, 1, 1, 2, 1, 1, 1]
    indexes = np.arange(len(row)) if split else np.r_[0, np.cumsum(units)]
    # Clock dials at the center of the bank can be hidden by the arm.
    # Neither outer end may be imputed. Only select a visible target.
    if indexes[-1] not in (5, 7):
        raise ValueError("incomplete_knob_row")
    if burner in BURNERS:
        selected = (0, 1, indexes[-1] - 1, indexes[-1])[BURNERS.index(burner)]
    elif split and burner in CENTRAL[:2]:
        # Split panels have a wider middle gap, with the clock controls
        # nearest the gap. Reject a uniform row with ambiguous markings.
        selected = 2 if burner == "front center" else 5
    else:
        raise ValueError("ambiguous_center_burner")
    hit = row[indexes == selected]
    if len(hit) != 1:
        raise ValueError("occluded_burner")
    return hit[0]


def _panel(cloud, *, rear, working):
    """Separate all protrusions from the observed metal plane, including light-colored dials."""
    x, y, z = cloud.T
    if rear:
        low, high = 0.64, 0.96
        band = (z > 0.31) & (z < 0.54)
    else:
        low, high = (0.42, 0.72) if working else (0.11, 0.31)
        band = (z > 0.01) & (z < 0.212)
    visible = band & (abs(y) < 0.53)
    counts, edges = np.histogram(x[visible], bins=round((high - low) / 0.002), range=(low, high))
    face = edges[np.argmax(counts)] + 0.001
    if counts.max() < 110:
        return np.empty((0, 4))
    # The oven front may stand in front of a thin inset control strip.
    # Try a second observed peak only when the main panel has no usable bank.
    options = [face]
    if not rear:
        for i in np.argsort(-counts)[:3]:
            candidate = edges[i] + 0.001
            if counts[i] > 0.4 * counts.max() and 0.004 < candidate - face < 0.016:
                options.append(candidate)
    for plane in options:
        active = visible & (x < plane - 0.007) & (x > plane - 0.054) & (z > (0.346 if rear else 0.046))
        if working:
            active &= abs(y + 0.30) < 0.13
        row = np.asarray(list(_components(cloud[active])))
        if len(row) >= (1 if working else 4):
            return row
    return np.empty((0, 4))


def _contact(feature):
    """Contact on the end cap. Use observed dial width to estimate its radius."""
    x, y, top, width = feature
    if top > 0.144:
        return np.array([x + 0.006, y, top - 0.027])
    radius = 0.024 if top < 0.124 else (0.027 if width > 0.045 else 0.021)
    inset = 0.007 if radius > 0.022 else 0.003
    return np.array([x + inset, y, top - radius])


def _local(cloud, expected):
    """Confirm an isolated front dial when the oven face is hidden by the arm."""
    x, y, z = (cloud - expected).T
    patch = cloud[(x > -0.021) & (x < 0.011) & (abs(y) < 0.044) & (abs(z) < 0.037)]
    if not 24 <= len(patch) <= 175:
        return None
    low, high = np.quantile(patch, [0.03, 0.97], axis=0)
    depth, width, rise = high - low
    if not (0.009 < depth < 0.024 and 0.021 < width < 0.056 and 0.022 < rise < 0.056):
        return None
    # The lower edge is partly hidden. The end cap and visible upper rim
    # provide a more stable height than the middle of the observed points.
    center = _contact([low[0], (low[1] + high[1]) * 0.5, high[2], width])
    if np.linalg.norm(center - expected) > 0.011:
        return None
    return center


def estimate(obs, burner, *, working, expected=None):
    views = [obs["cameras"]["robot0_agentview_" + side] for side in ("left", "right")]
    proprio = obs["proprioception"]
    points = np.concatenate([_front(view, proprio, working) for view in views])
    row = np.asarray(list(_components(points)))
    if not working and 4 <= len(row) <= 6 and burner in BURNERS and np.median(row[:, 2]) < 0.144:
        try:
            return _contact(_match(row, burner))
        except ValueError:
            pass
    cloud = np.concatenate([_points(view, proprio) for view in views])
    top = _top(cloud, burner, working)
    if top is not None and (expected is None or expected[2] > 0.21):
        return top
    front = _panel(cloud, rear=False, working=working)
    if working:
        for bank in (front, row):
            near = [p for p in bank if abs(p[1] + 0.30) < 0.05]
            if expected is not None:
                near = [p for p in near if np.linalg.norm(_contact(p) - expected) < 0.017]
            if len(near) == 1:
                return _contact(near[0])
            if near:
                break
        if expected is not None and expected[2] < 0.19:
            local = _local(cloud, expected)
            if local is not None:
                return local
        raise ValueError("ambiguous_working_knob")
    if len(front) >= 4:
        wide = register(front, burner, horizontal=False)
        if wide is not None:
            return _contact(wide)
        if len(front) <= 6 and np.median(front[:, 2]) < 0.145 and burner in BURNERS:
            try:
                return _contact(_match(front, burner))
            except ValueError:
                pass
        return _contact(_even_bank(front, burner))
    return _contact(_even_bank(_panel(cloud, rear=True, working=False), burner))
