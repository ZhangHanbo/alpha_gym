"""Private reset geometry. Distances compare unordered object centres in metres."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from ..util import digest

THRESHOLDS = (0.01, 0.02, 0.05)


def xy_points(env, audit):
    """Reproduce the recorded identity before using higher precision coordinates."""
    import hashlib

    points = np.asarray(audit.get("object_xy_m"), dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Missing or invalid object XY geometry")
    if env == "dual_franka":
        identity = digest(sorted(map(tuple, np.round(points, 4))))
    elif env in ("libero_classic", "libero_pro"):
        planar = np.asarray(sorted(map(tuple, np.rint(points * 1e6))), dtype="<i8")
        identity = hashlib.sha256(planar.tobytes()).hexdigest()
    else:
        raise ValueError(f"No calibrated planar comparison for {env}")
    if identity != audit["fingerprint"]:
        raise ValueError("Geometry disagrees with reset fingerprint")
    return points


def bottleneck(left, right):
    """Minimize maximum Euclidean distance over bijections, without greedy reuse."""
    from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]
    from scipy.spatial.distance import cdist  # type: ignore[import-untyped]

    if len(left) != len(right) or not len(left):
        raise ValueError("Object counts must be equal and nonzero")
    distances = cdist(left, right)
    lower = max(distances.min(axis=0).max(), distances.min(axis=1).max())
    if len(set(distances.argmin(axis=1))) == len(left):
        return float(lower)
    values = np.unique(distances[distances >= lower])
    lo, hi = 0, len(values) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        forbidden = distances > values[mid]
        if forbidden[linear_sum_assignment(forbidden)].any():
            lo = mid + 1
        else:
            hi = mid
    return float(values[lo])


def screen(cases):
    """Filter by centroid, a lower bound on bottleneck distance. Keep review witnesses."""
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    groups = defaultdict(list)
    for key, item in sorted(cases.items()):
        xy = xy_points(item["env"], item)
        frame = "libero" if item["env"].startswith("libero_") else item["env"]
        groups[frame, len(xy)].append((key, item["role"], xy))
    pairs = 0
    counts: Counter = Counter()
    transitions: Counter = Counter()
    nearest: dict[str, tuple[float, str]] = {}
    training = set()
    for members in groups.values():
        sizes = Counter(role for _, role, _ in members)
        pairs += (len(members) ** 2 - sum(n * n for n in sizes.values())) // 2
        centers = np.array([xy.mean(axis=0) for _, _, xy in members])
        tree = cKDTree(centers)
        for i, (a, first, left) in enumerate(members):
            for j in tree.query_ball_point(centers[i], THRESHOLDS[-1] + 1e-12):
                b, second, right = members[j]
                if j <= i or first == second:
                    continue
                distance = bottleneck(left, right)
                for limit in THRESHOLDS:
                    counts[limit] += int(distance <= limit)
                if distance <= 0.02:
                    transitions["/".join(sorted((first, second)))] += 1
                    for key, role, other in ((a, first, b), (b, second, a)):
                        if role == "production":
                            training.add(key)
                        if key not in nearest or (distance, other) < nearest[key]:
                            nearest[key] = (distance, other)
    return dict(
        comparable_cross_role_pairs=pairs,
        cross_role_pairs_by_radius_m={str(x): counts[x] for x in THRESHOLDS},
        role_pairs_at_2cm=dict(sorted(transitions.items())),
        production_cases_at_2cm=len(training),
        closest_at_2cm={k: dict(distance_m=d, other=other) for k, (d, other) in sorted(nearest.items())},
    )
