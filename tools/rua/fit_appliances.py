"""Build translation-invariant control detectors in a RoboCasa365 training environment.

Only fixture variants selected by the training styles contribute. We never
instantiate a kitchen or read an evaluation or rollout file. Contact labels
are used offline to align sparse depth features to the control. The exported
filters contain no identifiers, scene poses, images, meshes or object lists.
"""

from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path

import numpy as np


def all_train(assets, key):
    import yaml

    folder = assets / "scenes/kitchen_styles/train"
    return sorted({yaml.safe_load(style.read_text())[key] for style in folder.glob("style*.yaml")})


def load(assets, key, name):
    import yaml

    mj = import_module("mujoco")
    fixtures = import_module("robocasa.models.fixtures")

    reg = yaml.safe_load((assets / "fixtures/fixture_registry" / f"{key}.yaml").read_text())
    cls = {
        "blender": fixtures.Blender,
        "electric_kettle": fixtures.ElectricKettle,
        "coffee_machine": fixtures.CoffeeMachine,
        "toaster": fixtures.Toaster,
        "stand_mixer": fixtures.StandMixer,
        "toaster_oven": fixtures.ToasterOven,
    }[key]
    fix = cls(**{**reg["default"], **reg[name]})
    m = mj.MjModel.from_xml_string(fix.get_xml())
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    return m, d, fix


def xyz(m, d, g):
    return d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ m.geom_aabb[g, :3]


def surface(m, d, *, include_glass=False):
    """Sample by triangle area. Glass contributes to RGB but not the depth buffer."""
    mj = import_module("mujoco")

    rng = np.random.default_rng(7629)
    groups = []
    for g in range(m.ngeom):
        k = m.geom_dataid[g]
        if (
            k < 0
            or m.geom_group[g] != 1
            or "reg_" in m.geom(g).name
            or m.geom_type[g] != mj.mjtGeom.mjGEOM_MESH
        ):
            continue
        if m.geom_matid[g] >= 0 and m.mat_rgba[m.geom_matid[g], 3] < (0.01 if include_glass else 0.999):
            continue
        i = m.mesh_vertadr[k]
        j = m.mesh_faceadr[k]
        mesh = m.mesh_vert[i : i + m.mesh_vertnum[k]]
        v = np.einsum("ni,ji->nj", mesh, d.geom_xmat[g].reshape(3, 3)) + d.geom_xpos[g]
        groups.append(v[m.mesh_face[j : j + m.mesh_facenum[k]]])
    faces = np.vstack(groups)
    p, q, r = faces.transpose(1, 0, 2)
    probs = np.linalg.norm(np.cross(q - p, r - p), axis=1)
    ids = rng.choice(len(faces), size=110000, p=probs / np.sum(probs))
    u, v = rng.random((2, len(ids), 1))
    u = np.sqrt(u)
    return p[ids] * (1 - u) + q[ids] * u * (1 - v) + r[ids] * u * v


def buttons(key, m, d, fix):
    tag = {
        "electric_kettle": "button_lid_main",
        "coffee_machine": "start_button",
        "blender": "power_button_main",
    }[key]
    gs = [g for g in range(m.ngeom) if m.geom(g).name.startswith(fix.naming_prefix + tag)]
    labels = [xyz(m, d, g) for g in gs]
    pitch = -np.pi / 2
    if key == "blender":
        axis = d.xaxis[m.joint(fix.naming_prefix + "power_button_joint").id]
        pitch = -np.arctan2(axis[1], -axis[2])
    if key == "electric_kettle":
        pitch = 0.0
    return np.array(labels), pitch


def build(assets, key, name):
    m, d, fix = load(assets, key, name)
    b, pitch = buttons(key, m, d, fix)
    shift = np.array(fix.origin_offset)
    shift[2] -= fix.size[2] / 2
    pts = surface(m, d)

    def align(p):
        return (p - shift)[:, [1, 0, 2]] * [1, -1, 1]

    # Suppress repeated samples of the same surface and canonicalize order.
    sampled = np.unique(np.rint(align(pts) * 333).astype("i2"), axis=0)
    return sampled.astype(float) / 333, align(b), pitch


def descriptor(pts, buttons, angle, rng):
    """Depth votes in 4 mm bins, relative to the highest start control.

    Approximate self-occlusion by keeping the nearest return per angular
    bin from two nominal viewpoints. Downsample to 256 votes per filter.
    """
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    center = buttons[np.argmax(buttons[:, 2])] @ R
    p = np.einsum("ni,ij->nj", pts[pts[:, 2] > 0.037], R)
    views: list[int] = []
    for sign in (-1, 1):
        rays = p + [0.93, sign * 0.35, -0.82]
        norm = np.linalg.norm(rays, axis=-1)
        order = np.argsort(norm)
        uv = np.rint((rays[order] / norm[order, None])[:, 1:] * 112).astype(np.int32)
        chosen = np.unique(uv[:, 0] * 512 + uv[:, 1], return_index=True)[1]
        views.extend(order[chosen])
    q = p[np.unique(views)]
    if len(q) < 250:
        raise ValueError("Insufficient visible surface for a control detector")
    cells = np.rint(q * 1000 / 11).astype(int)
    sample = rng.permutation(len(q))
    k = cells[sample]
    sub = sample[np.unique((k[:, 0] * 512 + k[:, 1]) * 512 + k[:, 2], return_index=True)[1]]
    idx = rng.choice(sub, 256, replace=(len(sub) < 256))
    return np.rint((q[idx] - center) * 250).astype(np.int16), int(round(center[2] * 1000))


def fit(assets):
    out = {}
    rng = np.random.default_rng(4527)
    for key in ("electric_kettle", "coffee_machine", "blender"):
        surfaces = []
        parameters = []
        for name in all_train(assets, key):
            points, labels, pitch = build(assets, key, name)
            angles = np.arange(-0.88, 0.89, 0.11) if key == "electric_kettle" else (0.0,)
            for angle in angles:
                votes, height = descriptor(points, labels, angle, rng)
                surfaces.append(votes)
                parameters.append([height, round(pitch * 1000)])
        if not surfaces:
            raise ValueError(f"Missing training styles for {key}")
        out[key] = np.array(surfaces)
        out[key + "_controls"] = np.array(parameters, "i2")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fixtures = import_module("robocasa.models.fixtures")

    if fixtures.__file__ is None:
        raise ValueError("Expected a local RoboCasa installation with training assets")
    assets = Path(fixtures.__file__).resolve().parents[1] / "assets"
    filters = fit(assets)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **filters)


if __name__ == "__main__":
    main()
