"""Fit a hinged front panel in the robot frame from projected camera returns."""

from __future__ import annotations

import math

import numpy as np


def _surface(cloud, *, oven):
    """Search vertical cross-sections for a coherent sloping sheet on one side.

    Long appliance doors can be exactly edge-on to one of the two cameras.
    Their thin visible outline is enough for a robust x-z line estimate.
    Partition by side before scoring so that opposite cabinets cannot vote
    for a common plane.
    """
    x, y, z = cloud.T
    visible = (
        (abs(y) > 0.18)
        & (abs(y) < 0.95)
        & (x > -0.25)
        & (x < (0.54 if oven else 0.295))
        & (z > -0.44)
        & (z < 0.162)
    )
    points = cloud[visible]
    if len(points) < 55:
        raise ValueError("appliance_panel_not_visible")
    x, y, z = points.T
    side = np.where(y > 0, 400, 0)
    candidates = []
    for angle in np.arange(0.93, 1.34, 0.008) if oven else np.arange(0.41, 0.94, 0.008):
        d = x * np.cos(angle) + z * np.sin(angle)
        buckets = ((d + 0.80) / 0.004).astype(int) + side
        counts = np.bincount(buckets, minlength=800)
        mass = counts[:-2] + counts[1:-1] + counts[2:]
        peak = mass.argmax() + 1
        if mass[peak - 1] < 55:
            continue
        mask = abs(buckets - peak) <= 1
        along = z[mask] * np.cos(angle) - x[mask] * np.sin(angle)
        span = np.ptp(np.quantile(along, (0.025, 0.975)))
        median = np.median(d[mask])
        residual = np.median(abs(d[mask] - median))
        score = mask.sum() * min(1.0, span / 0.22) / (residual + 0.0025)
        candidates.append((score, angle, span, median, mask))
    if not candidates:
        raise ValueError("appliance_panel_not_visible")
    _, angle, span, intercept, chosen = max(candidates, key=lambda c: c[0])
    position = points[chosen]
    if span < 0.15:
        if oven:
            raise ValueError("insufficient_panel_outline")
        # Only the projecting end of a tall door may be visible to both
        # cameras. Recover the hinge from its upper lip and nominal depth.
        rim = points[(z > 0.035) & (z < 0.145) & (x < 0.17)]
        if len(rim) < 210 or np.ptp(rim[:, 1]) < 0.18:
            raise ValueError("insufficient_panel_outline")
        position = rim
        angle = 0.55
        intercept = np.median(rim[:, 0] * math.cos(angle) + rim[:, 2] * math.sin(angle))
    if abs(np.mean(np.sign(position[:, 1]))) < 0.85:
        raise ValueError("ambiguous_appliance_side")
    edge = np.quantile(abs(position[:, 1]), 0.018)
    return position, math.copysign(edge, np.median(position[:, 1])), float(angle), float(intercept)


def lower_panel(cloud, *, oven=False):
    """Estimate the hinge from the panel equation, visible edge and mounting dimensions."""
    points, edge_y, angle, offset = _surface(cloud, oven=oven)
    if oven:
        x, y, z = cloud.T
        fascia = x[(abs(y) > 0.25) & (abs(y) < 0.86) & (z > 0.18) & (z < 0.242) & (x > 0.28) & (x < 0.7)]
        if len(fascia) < 40:
            raise ValueError("oven_fascia_not_visible")
        hist, edges = np.histogram(fascia, bins=105, range=(0.28, 0.70))
        xx = edges[int(np.argmax(hist))] + 0.002 - 0.01
        zz = (offset - 0.02 - xx * math.cos(angle)) / math.sin(angle)
        half = 0.36
    else:
        # The exposed inner face lies about 2 cm ahead of the hinge.
        # Tall fronts may instead expose a deeply recessed top cap.
        highest = np.quantile(points[:, 2], 0.99)
        compact = angle > 0.73
        zz = -0.513 if compact else (-0.611 if -0.10 < highest < -0.025 else -0.585)
        thickness = 0.025 if compact else 0.022
        if angle < 0.58 and highest > 0.03:
            zz = -0.61
            thickness = 0.060 if angle > 0.52 else 0.004
        xx = (offset - thickness - zz * math.sin(angle)) / math.cos(angle)
        half = 0.293
    yy = edge_y + math.copysign(half, edge_y)
    if not (0.28 < xx < 0.76 and 0.39 < abs(yy) < 0.85 and -0.69 < zz < -0.12):
        raise ValueError("appliance_footprint_inconsistent")
    return np.array([xx, yy, zz]), angle
