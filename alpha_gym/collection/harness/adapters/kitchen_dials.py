"""Geometric registration for tabletop and wide-panel stove controls.

Each pattern specifies nominal height, relative dial spacings in metres
and semantic roles. Require measurements at both ends of the row.
"""

from __future__ import annotations

import numpy as np

FL, RL, RR, FR = "front left", "rear left", "rear right", "front right"
FC, RC, C = "front center", "rear center", "center"
# A dash is a timer or a thermostat. It is useful for fitting, never a target.
HORIZONTAL = (
    (0.236, (0, 0.261, 0.346, 0.600, 0.684), (FL, FC, RC, RR, FR)),
    (0.232, (0, 0.176, 0.280, 0.383, 0.485), (FL, FC, RC, RR, FR)),
    (0.24, (0, 0.229, 0.350, 0.518, 0.639), (FL, RC, FC, RR, FR)),
    (0.232, (0, 0.091, 0.192, 0.288), (FL, RL, RR, FR)),
    (0.233, (0, 0.104, 0.209, 0.314, 0.420), (FL, RL, C, RR, FR)),
    (0.237, (0, 0.084, 0.171, 0.256, 0.342), (FL, RL, C, RR, FR)),
)
WIDE = (
    (0.119, (0, 0.116, 0.227, 0.339, 0.451, 0.556), (FL, RL, "-", "-", RR, FR)),
    (0.148, (0, 0.116, 0.224, 0.332, 0.442, 0.552, 0.662), ("-", "-", FL, RL, C, RR, FR)),
    (0.097, (0, 0.095, 0.194, 0.293, 0.503, 0.603, 0.700, 0.797), (FL, RL, FC, "-", "-", RC, RR, FR)),
    (0.158, (0, 0.111, 0.223, 0.336, 0.459, 0.577, 0.689, 0.799), (FL, RL, FC, "-", "-", RC, RR, FR)),
    (0.137, (0, 0.095, 0.190, 0.285, 0.384, 0.479, 0.574, 0.670), (FL, RL, FC, "-", "-", RC, RR, FR)),
    (0.113, (0, 0.090, 0.193, 0.279, 0.380, 0.472, 0.567, 0.656), (FL, RL, "-", "-", FC, RC, RR, FR)),
    (0.153, (0, 0.123, 0.245, 0.368, 0.490, 0.601, 0.723), (FL, RL, C, "-", "-", RR, FR)),
    (0.105, (0, 0.123, 0.251, 0.386, 0.497, 0.608), (FL, RL, "-", "-", RR, FR)),
)


def register(row, burner, *, horizontal):
    """Resolve the requested dial by geometry. Reobserve it after approaching."""
    if not 4 <= len(row) <= 10 or burner not in (FL, RL, RR, FR, FC, RC, C):
        return None
    bank = row[np.argsort(-row[:, 1])]
    fits = []
    for height, shape, roles in HORIZONTAL if horizontal else WIDE:
        if burner not in roles:
            continue
        if not horizontal and abs(np.median(bank[:, 2]) - height - 0.024) > 0.015:
            continue
        spans = np.array(shape)
        target = roles.index(burner)
        for anchor in bank:
            distances = abs(bank[:, 1, None] - (anchor[1] - spans))
            closest = np.argmin(distances, axis=0)
            controls = bank[closest]
            match = (
                (np.min(distances, axis=0) < 0.015)
                & (abs(controls[:, 0] - anchor[0]) < 0.009)
                & (abs(controls[:, 2] - anchor[2]) < 0.010)
            )
            hits = int(match.sum())
            if horizontal and not match.all():
                continue
            if not horizontal and not (match[0] and match[-1] and hits >= max(5, len(shape) - 2)):
                continue
            aligned = (abs(bank[:, 0] - anchor[0]) < 0.009) & (abs(bank[:, 2] - anchor[2]) < 0.010)
            if np.any(aligned & (np.min(distances, axis=1) > 0.017)):
                continue
            origin = np.median(controls[match, 1] + spans[match])
            err = np.max(abs(controls[match, 1] + spans[match] - origin))
            if err > 0.013:
                continue
            center = np.median(controls[match], axis=0)
            center[1] = origin - spans[target]
            fits.append((hits, err, center))
    if not fits:
        return None
    fits.sort(key=lambda f: (-f[0], f[1]))
    support, error, best = fits[0]
    if any(
        n == support and residual < error + 0.003 and np.linalg.norm(other[:3] - best[:3]) > 0.021
        for n, residual, other in fits[1:]
    ):
        raise ValueError("ambiguous_knob_layout")
    return best
