"""Controlled public sensor failures for independent training-scene evaluation."""

from __future__ import annotations

import numpy as np

from ..recording import arrays
from ..util import append


def outage(folder, obs, calibration, profile, tick):
    """Drop a single sensor modality for the first ten ticks, then allow recovery."""
    if tick >= 10:
        return obs, calibration
    original = {}
    frames = {}
    extra = dict(calibration)
    for camera, data in obs["cameras"].items():
        affected = ("rgb",) if profile == "benchmark_rgb" else ("depth", "depth_valid")
        changed = {}
        for key in affected:
            if key in data:
                original[f"{camera}/{key}"] = data[key]
                changed[key] = np.zeros_like(data[key])
        frames[camera] = {**data, **changed}
        if profile == "robot_rgbd":
            extra[camera] = {**extra[camera], **changed}
    artifact = arrays(folder / f"clean-{tick:06d}.npz", original)
    append(folder / "perturbations.jsonl", dict(step=tick, mode="sensor-outage", original=artifact))
    return dict(obs, cameras=frames), extra
