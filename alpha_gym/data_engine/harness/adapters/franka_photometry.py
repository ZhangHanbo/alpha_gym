"""Opt-in two-mode colour normalization fitted only to public, uncompressed RGB training frames."""

from __future__ import annotations

from collections import Counter

import numpy as np


def _validate(rgb):
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError("Expected a nonempty three-channel uint8 image")


def calibrate(frames):
    """Find bright and shaded modes for each saturated channel. Never infer missing modes."""
    counts: list[Counter] = [Counter() for _ in range(3)]
    for rgb in frames:
        _validate(rgb)
        peak = rgb.max(axis=2)
        keep = (peak >= 95) & (peak > 2 * rgb.min(axis=2).astype(np.int16))
        colors, freq = np.unique(rgb[keep], axis=0, return_counts=True)
        for color, n in zip(colors, freq):
            counts[int(color.argmax())][tuple(int(x) for x in color)] += int(n)
    pairs = []
    for channel, hist in enumerate(counts):
        if not hist:
            raise ValueError("No saturated training pixels")
        order = sorted(hist, key=lambda c: (-hist[c], c))
        bright = order[0]
        for darker in order[1:]:
            ratio = darker[channel] / bright[channel]
            chroma = np.max(
                np.abs(np.asarray(bright) / bright[channel] - np.asarray(darker) / darker[channel])
            )
            if 0.85 <= ratio <= 0.94 and chroma <= 0.02 and hist[darker] * 100 >= hist[bright]:
                pairs.append(
                    dict(dark=list(darker), bright=list(bright), support=[hist[darker], hist[bright]])
                )
                break
        else:
            raise ValueError("No supported shaded training mode")
    return pairs


def correct(rgb, pairs):
    """Apply exact palette matches conservatively. Preserve every unrelated pixel."""
    _validate(rgb)
    out = rgb.copy()
    for pair in pairs:
        mask = np.all(rgb == np.asarray(pair["dark"], dtype=np.uint8), axis=2)
        out[mask] = pair["bright"]
    return out
