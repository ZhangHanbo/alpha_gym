"""Fit class prototypes on the first disjoint training pilot of each LIBERO object task.

Collect under each native launcher. Only the offline fit uses simulator body
information to associate visible image regions with supervision labels.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from alpha_gym.data_engine.cases import validate
from alpha_gym.data_engine.harness.adapters.groceries import components
from alpha_gym.data_engine.tasks.manifest import _record
from alpha_gym.data_engine.tasks.upstream import references


def collect(root, edition):
    from alpha_gym import make_env
    from alpha_gym.data_engine.privileged.libero import _sim

    for ref in references(edition):
        if "/libero_object" not in ref:
            continue
        row = _record(ref, 0, "train")
        if row["role"] != "pilot":
            raise ValueError("Expected a pilot")
        with make_env(validate(row)) as env:
            obs, info = env.reset()
            if info["success"]:
                raise ValueError("Already solved pilot")
            import mujoco  # type: ignore[import-not-found]

            sim = _sim(env)
            m, d = sim.model._model, sim.data._data
            camera = obs["cameras"]["agentview"]
            h, w = camera["rgb"].shape[:2]
            raster = sim.render(camera_name="agentview", width=w, height=h, segmentation=True)[::-1]
            visible = raster[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)
            labels = np.where(visible, m.geom_bodyid[np.where(visible, raster[..., 1], 0)], -1)
            objects = {}
            for i in range(m.nbody):
                name = m.body(i).name
                if name.endswith("_1_main"):
                    objects[name] = {"id": i, "p": d.xpos[i].tolist()}
            folder = root / ref.replace("/", "-") / "0"
            folder.mkdir(parents=True, exist_ok=False)
            (folder / "private.json").write_text(json.dumps(dict(row=row, objects=objects)), encoding="utf8")
            np.savez_compressed(folder / "pilot.npz", **camera, labels=labels)


def fit(root):
    samples = defaultdict(list)
    for file in sorted(root.glob("*/0/pilot.npz")):
        meta = json.loads((file.parent / "private.json").read_text(encoding="utf8"))
        row = meta["row"]
        validate(row)
        if (
            row.get("track") != "train"
            or row["role"] != "pilot"
            or row["ordinal"] != 0
            or "/libero_object" not in row["task_ref"]
        ):
            raise ValueError("Unregistered pilot")
        with np.load(file, allow_pickle=False) as raw:
            camera = {k: v if v.shape else v.item() for k, v in raw.items()}
        labels = camera.pop("labels").ravel()
        objects = {
            v["id"]: (n.removesuffix("_1_main"), np.array(v["p"])[:2]) for n, v in meta["objects"].items()
        }
        seen = set()
        for group, x, center, _, _ in sorted(components(camera), key=lambda item: -len(item[0])):
            values, counts = np.unique(labels[group], return_counts=True)
            best = values[counts.argmax()]
            if best in seen or best not in objects or counts.max() < 0.60 * len(group):
                continue
            seen.add(best)
            name, point = objects[best]
            samples[name].append((x, point - center))
    if len(samples) != 21:
        raise ValueError("Incomplete set of pilot classes")
    return {
        label: [np.median(v, axis=0).round(5).tolist() for v in zip(*values, strict=True)]
        for label, values in sorted(samples.items())
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--collect", choices=("libero_classic", "libero_pro"))
    mode.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.collect:
        collect(args.root, args.collect)
    else:
        payload = '"""Image-space prototypes fitted by tools/rua/fit_groceries.py."""\n\n'
        args.output.write_text(payload + "PROTOTYPES = " + repr(fit(args.root)) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
