"""Small image regressor for uncalibrated, 128 px LIBERO agent views.

Training uses disjoint seeded RGB-D observations from the two training
runtimes. All deploy-time features come from the RGB image, including
component selection and centroids. This is specific to the tabletop pilots.
"""

from __future__ import annotations

from hashlib import sha256

import numpy as np

from .libero_weights import WEIGHTS

VERSION = "libero-rgb-ridge-v1"


def features(rgb: np.ndarray, query: str) -> np.ndarray:
    """Monocular shape features. Reject ambiguous or out-of-profile observations."""
    from scipy.ndimage import label  # type: ignore[import-untyped]

    if rgb.shape != (128, 128, 3) or rgb.dtype != np.uint8:
        raise ValueError("requires_128px_rgb")
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    rg, gb = r - g, g - b
    if query == "bowl":
        mask = (np.ptp(rgb, axis=-1) < 10) & (rg <= 0) & (gb <= 2) & (r > 65) & (r < 201)
    elif query == "plate":
        mask = (rg > 9) & (rg < 34) & (gb >= 0) & (gb < 11) & (r >= 70) & (r < 188)
    elif query == "middle drawer":
        mask = (rgb.mean(axis=2) < 49) & (rg >= 0) & (gb >= 0) & (rg < 12) & (gb < 12)
    else:
        raise ValueError("unknown_query")
    labels, count = label(mask, np.ones((3, 3)))
    candidates = []
    for index in range(1, count + 1):
        region = labels == index
        pixels = np.argwhere(region)
        if len(pixels) < 24:
            continue
        h, w = np.ptp(pixels, axis=0)
        if query == "bowl" and not (
            11 <= w <= 21 and 7 <= h <= 15 and 70 < rgb[region].mean() < 143 and np.median(rg[region]) < 0
        ):
            continue
        if query == "plate" and not (14 <= w <= 26 and 7 <= h <= 21):
            continue
        if query == "middle drawer" and not (
            len(pixels) >= 320 and np.median(rg[region]) > 1 and np.median(rgb[region]) < 39
        ):
            continue
        candidates.append(pixels)
    if len(candidates) != 1:
        raise ValueError("ambiguous_components" if candidates else "object_not_visible")
    pixels = candidates[0]
    return np.r_[1.0, pixels.mean(axis=0), pixels.min(axis=0), pixels.max(axis=0)]


def predict(rgb: np.ndarray, query: str) -> dict:
    if query not in WEIGHTS:
        return dict(status="unsupported", reason="unknown_query")
    try:
        x = features(rgb, query)
    except ValueError as error:
        return dict(status="uncertain", reason=str(error))
    weights = np.asarray(WEIGHTS[query], dtype="<f8")
    prediction = x @ weights
    return dict(
        status="success",
        method=VERSION,
        frame="world",
        position=prediction.tolist(),
        features=x.tolist(),
        weights_sha256=sha256(weights.tobytes()).hexdigest(),
    )
