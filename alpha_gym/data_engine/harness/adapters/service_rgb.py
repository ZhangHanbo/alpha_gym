"""Monocular service-table landmarks. No calibration or depth in the inference path.

The compact regression is fitted from public RGB-D pilot observations with
tools/rua/fit_service.py. Reject other resolutions and uncertain components.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage  # type: ignore[import-untyped]

from .libero_rgb import features

PALETTE = ("red", "green", "yellow", "blue", "violet", "cyan")


def describe(rgb):
    if rgb.shape != (128, 128, 3) or rgb.dtype != np.uint8:
        raise ValueError("requires_128px_rgb")
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    mask = (np.ptp(rgb, axis=2) < 15) & (r <= g) & (g - b <= 2) & (r > 39) & (r < 214)
    labels, count = ndimage.label(mask, np.ones((3, 3)))
    bowls = []
    for i in range(1, count + 1):
        pixels = np.argwhere(labels == i)
        if not 53 <= len(pixels) <= 270:
            continue
        h, w = np.ptp(pixels, axis=0)
        v = rgb[labels == i].astype(float)
        if 6 <= h <= 17 and 10 <= w <= 22 and 70 < v.mean() < 140 and np.median(v[:, 0] - v[:, 1]) < 0:
            bowls.append(pixels.mean(0))
    return np.asarray(bowls).reshape(-1, 2)


def patches(rgb):
    points = {}
    for bits, name in enumerate(PALETTE, 1):
        channel = (np.array([1, 2, 4]) & bits) > 0
        color = (rgb[..., channel].min(-1) > 93) & (rgb[..., ~channel].max(-1) < 54)
        pixels = np.argwhere(color)
        if len(pixels) < 25 or np.ptp(pixels, axis=0).max() > 22:
            raise ValueError("ambiguous_station")
        points[name] = pixels.mean(0)
    return points


def basis(pixels):
    row, col = (np.asarray(pixels, float) - 63.5) / 32.0
    return np.array([1.0, row, col, row * row, row * col, row**3, row * row * col])


def plate_position(rgb):
    from .service_weights import PATCHES, PLATE

    return basis(features(rgb, "plate")[1:3]) @ PATCHES + PLATE


def measure(rgb, initial):
    from .service_weights import BOWLS, PATCHES

    bowls = [basis(pixel) @ BOWLS for pixel in describe(rgb)]
    stations = {}
    if initial:
        stations = {k: basis(v) @ PATCHES for k, v in patches(rgb).items()}
        stations["plate"] = plate_position(rgb)
    return bowls, stations
