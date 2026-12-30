"""Train depth and stereo filters for a countertop oven from isolated pretraining fixtures."""

from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path

import numpy as np

from tools.rua.fit_appliances import all_train, descriptor, load, surface, xyz
from tools.rua.fit_contours import _VIEWS, _outline


def _base(p):
    return np.asarray(p)[..., [1, 0, 2]] * [1, -1, 1]


def _control(model, data, stem, name, anchor):
    joint = model.joint(stem + name + "_joint").id
    axis = _base(data.xaxis[joint])
    pos = _base(data.xanchor[joint]) - anchor
    geom = model.geom(stem + (name if name != "door" else "door_handle") + "_main").id
    center = _base(xyz(model, data, geom)) - anchor
    radius = model.geom_aabb[geom, 3:]
    rotation = data.geom_xmat[geom].reshape(3, 3)
    if name == "door":
        return [*center, *pos, model.jnt_range[joint, 1], np.max(radius)]
    fin = _base(rotation[:, int(np.argmax(radius))])
    yaw = np.arctan2(fin[1], fin[2]) % np.pi
    return [*center, *pos, yaw, np.arctan2(axis[2], axis[0])]


def build(assets):
    rng = np.random.default_rng(39453)
    votes, targets, edges = [], [], []
    for name in all_train(assets, "toaster_oven"):
        m, d, fix = load(assets, "toaster_oven", name)
        # Reference the front face over the work surface. Do not encode the
        # fixture location, model identifier, style or task in the filters.
        anchor = _base(fix.origin_offset) - np.array([fix.size[1] / 2, 0, fix.size[2] / 2])
        points = _base(surface(m, d)) - anchor
        cells = np.unique(np.rint(points * 333).astype("i2"), axis=0).astype(float) / 333
        offsets, _ = descriptor(cells, np.zeros((1, 3)), 0, rng)
        votes.append(offsets)
        controls = [
            _control(m, d, fix.naming_prefix, key, anchor) for key in ("knob_time", "knob_temp", "door")
        ]
        targets.append(np.rint(np.asarray(controls) * 1000).astype("i2"))
        exterior = _base(surface(m, d, include_glass=True)) - anchor
        edges.append([[_outline(exterior, [0.44, y, 0.223], side) for side in (1, -1)] for y in _VIEWS])
    contour = np.stack(edges)
    return dict(
        surface=np.stack(votes),
        controls=np.stack(targets),
        contour=np.diff(contour, axis=-2, prepend=np.zeros_like(contour[..., :1, :])),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fixtures = import_module("robocasa.models.fixtures")
    if fixtures.__file__ is None:
        raise ValueError("Missing training assets")
    data = build(Path(fixtures.__file__).resolve().parents[1] / "assets")
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **data)


if __name__ == "__main__":
    main()
