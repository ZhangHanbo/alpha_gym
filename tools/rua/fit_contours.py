"""Fit oriented outlines from isolated pretraining appliances for two fixed RGB cameras.

The filters contain millimetre-scale offsets from a control, plus unsigned
image gradient directions. The controls and dimensions come from the same
ordered training fixtures as fit_appliances and fit_mechanisms. No scene,
episode, benchmark reset or simulator observation is an input to this fit.
"""

from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path

import numpy as np

from alpha_gym.data_engine.harness.adapters.kitchen_control_fit import _RANGES
from alpha_gym.data_engine.harness.adapters.kitchen_knob_rgb import _project
from tools.rua import fit_appliances as fit
from tools.rua import fit_mechanisms as mech

_SCALE = 2
_SAMPLES = 96
_VIEWS = (-0.28, -0.14, 0.0, 0.14, 0.28)


def _outline(points, position, side):
    """Select 3D offsets at equal arc lengths along the apparent boundary."""
    import cv2
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    uv = _project(points + position, side)
    xy = np.rint((uv - uv.min(0) + 3) * _SCALE).astype(int)
    mask = np.zeros((int(xy[:, 1].max() + 7), int(xy[:, 0].max() + 7)), np.uint8)
    mask[xy[:, 1], xy[:, 0]] = 1
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    boundaries, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    curve = max(boundaries, key=cv2.contourArea)[:, 0, :]
    if len(curve) < 50:
        raise ValueError("Insufficient silhouette")
    width = _SCALE * 2
    tangent = np.roll(curve, -width, axis=0) - np.roll(curve, width, axis=0)
    angle = np.arctan2(tangent[:, 1], tangent[:, 0]) + np.pi / 2
    arc = np.linalg.norm(curve - np.roll(curve, 1, axis=0), axis=1).cumsum()
    selected = np.searchsorted(arc, (np.arange(_SAMPLES) + 0.5) * arc[-1] / _SAMPLES)
    indices = np.full_like(mask, -1, dtype=int)
    indices[xy[:, 1], xy[:, 0]] = np.arange(len(points))
    chosen = curve[selected]
    ids = indices[chosen[:, 1], chosen[:, 0]]
    missing = ids < 0
    if missing.any():
        # Closing can bridge isolated gaps smaller than a camera pixel.
        ids[missing] = cKDTree(xy).query(chosen[missing])[1]
    directions = np.rint(angle[selected] / np.pi * 8).astype(int) % 8
    return np.column_stack((np.rint(points[ids] * 500), directions)).astype("i2")


def _target(key, model, data, fixture):
    if key == "toaster":
        center, _, angles = mech._levers(model, data, fixture)
    elif key in ("stand_mixer", "open_kettle"):
        center, _, angles = mech._hinge(model, data, fixture, key == "open_kettle")
    else:
        labels, _ = fit.buttons(key, model, data, fixture)
        transformed = mech._local(fixture, labels)
        center = transformed[np.argmax(transformed[:, 2])]
        angles = np.arange(-0.88, 0.89, 0.11) if key == "electric_kettle" else [0.0]
    return center, angles


def _filters(assets, key):
    kind = "electric_kettle" if key == "open_kettle" else key
    lo, hi = _RANGES[kind]
    for name in fit.all_train(assets, kind):
        model, data, fixture = fit.load(assets, kind, name)
        center, angles = _target(key, model, data, fixture)
        surface = mech._local(fixture, fit.surface(model, data, include_glass=key == "blender"))
        if not np.isfinite(surface).all() or np.max(abs(surface)) > 2.0:
            raise ValueError("Invalid local appliance coordinates")
        cells = np.unique(np.rint(surface * 333).astype("i2"), axis=0).astype(float) / 333
        for angle in angles:
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
            points = np.einsum("ni,ij->nj", cells - center, rotation)
            yield [
                [_outline(points, [(lo + hi) / 2, y, 0.223 + center[2]], side) for side in (1, -1)]
                for y in _VIEWS
            ]


def build(assets):
    filters = {}
    for key in (*_RANGES, "open_kettle"):
        data = np.stack(list(_filters(assets, key)))
        # Consecutive samples on a closed boundary tend to be close.
        filters[key] = np.diff(data, axis=-2, prepend=np.zeros_like(data[..., :1, :]))
    return filters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fixtures = import_module("robocasa.models.fixtures")
    if fixtures.__file__ is None:
        raise ValueError("Expected a local fixture package with pretraining styles")
    filters = build(Path(fixtures.__file__).resolve().parents[1] / "assets")
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **filters)


if __name__ == "__main__":
    main()
