"""Fit public RGB-D detectors for two articulated covers and a sliding lever.

Use isolated fixtures from pretraining styles only. No simulator episodes,
kitchen layouts, evaluation assets or reset observations enter this fit.
The result stores sparse surface votes relative to the visible control and
nominal dimensions in millimetres and milliradians.
"""

from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path

import numpy as np

from tools.rua import fit_appliances as fit


def _local(fixture, points):
    offset = np.asarray(fixture.origin_offset, dtype=float).copy()
    offset[2] -= fixture.size[2] / 2
    return (np.asarray(points) - offset)[..., [1, 0, 2]] * [1, -1, 1]


def _levers(model, data, fixture):
    handles = [
        g for g in range(model.ngeom) if model.geom(g).name.endswith("lever_handle") and model.geom_contype[g]
    ]
    slides = [j for j in range(model.njnt) if model.joint(j).name.endswith("lever_joint")]
    if len(handles) not in (1, 2) or len(handles) != len(slides):
        raise ValueError("Unsupported toaster slot geometry")
    centers = _local(fixture, [fit.xyz(model, data, g) for g in handles])
    separation = np.ptp(centers[:, 1]) / 2
    extents = [abs(data.geom_xmat[g].reshape(3, 3)) @ model.geom_aabb[g, 3:] for g in handles]
    _, depth, thickness = np.mean(extents, axis=0)
    travel = float(model.jnt_range[slides[0], 1])
    return centers.mean(axis=0), [0.0, travel, separation, depth, thickness], (0.0,)


def _hinge(model, data, fixture, kettle):
    joint = model.joint(fixture.naming_prefix + ("lid_joint" if kettle else "head_joint"))
    j = joint.id
    # Kettle lids settle below the hard stop. The stand mixer faces sideways.
    data.qpos[model.jnt_qposadr[j]] = joint.range[1] * (0.925 if kettle else 1.0)
    import_module("mujoco").mj_forward(model, data)
    pivot = data.xanchor[j]
    ids = np.flatnonzero((model.geom_bodyid == model.jnt_bodyid[j]) & (model.geom_contype != 0))
    reach = max(
        fit.xyz(model, data, g)[2]
        + abs(data.geom_xmat[g].reshape(3, 3)[2]) @ model.geom_aabb[g, 3:]
        - pivot[2]
        for g in ids
    )
    angles = np.arange(-0.88, 0.89, 0.11) if kettle else (-np.pi / 2,)
    return _local(fixture, pivot), [joint.range[1], reach, 0.0, 0.0, 0.0], angles


def build(assets):
    rng = np.random.default_rng(13456)
    result = {}
    for key in ("toaster", "stand_mixer", "electric_kettle"):
        bank = []
        params = []
        for name in fit.all_train(assets, key):
            m, d, fixture = fit.load(assets, key, name)
            center, dimensions, angles = (
                _levers(m, d, fixture)
                if key == "toaster"
                else _hinge(m, d, fixture, key == "electric_kettle")
            )
            surface = _local(fixture, fit.surface(m, d))
            if not np.isfinite(surface).all() or np.max(abs(surface)) > 2.0:
                raise ValueError("Invalid local appliance coordinates")
            # Canonicalize positions and reject duplicate samples before voting.
            cells = np.unique(np.rint(surface * 333).astype("i2"), axis=0).astype(float) / 333
            measurements = np.rint(np.array([*dimensions, surface[:, 2].max()]) * 1000).astype(int)
            for angle in angles:
                votes, height = fit.descriptor(cells, center[None, :], angle, rng)
                bank.append(votes)
                params.append([height, round(angle * 1000), *measurements])
        result[key] = np.stack(bank)
        result[key + "_params"] = np.asarray(params, dtype="i2")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fixtures = import_module("robocasa.models.fixtures")
    if fixtures.__file__ is None:
        raise ValueError("Expected a local fixture package with pretraining styles")
    weights = build(Path(fixtures.__file__).resolve().parents[1] / "assets")
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **weights)


if __name__ == "__main__":
    main()
