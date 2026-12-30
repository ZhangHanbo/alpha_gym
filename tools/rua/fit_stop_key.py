"""Fit the stop key appearance on a predeclared native RoboCasa training split.

Capture one reset per subprocess. The distribution contains local contrast
filters only. Keep calibration frames, labels and case records in the lab.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from alpha_gym.data_engine.cases import validate
from alpha_gym.data_engine.harness.adapters.kitchen_microwave import PITCH, WEIGHTS, rectified
from alpha_gym.data_engine.tasks.manifest import _record
from alpha_gym.data_engine.util import digest, read, write

TASK = "robocasa365/TurnOffMicrowave"
CALIBRATION = (0, 1, *range(28, 99))
CAMERA = "robot0_agentview_right"


def capture(root, index):
    from alpha_gym.data_engine.execution.host import open_case
    from alpha_gym.data_engine.privileged.state import sensors, state
    from alpha_gym.simulations.runtime import EpisodeRuntime

    if index not in CALIBRATION:
        raise ValueError("Reserved for evaluation")
    row = _record(TASK, index, "train")
    path = root / TASK.split("/")[1] / str(index)
    path.mkdir(exist_ok=False, parents=True)
    with open_case(validate(row)) as env, EpisodeRuntime(env) as runtime:
        raw, info = runtime.reset()
        backend = env._backend
        ob, _ = sensors(env, raw, "robot_rgbd")
        sim = backend._sim
        name = backend._native.unwrapped.env.microwave.name + "_stop_button"
        geom = sim.model._model.geom(name).id
        center = (
            backend._base_rotation().inv().apply(sim.data.geom_xpos[geom] - backend._state("base_position"))
        )
        np.savez_compressed(path / (CAMERA + ".npz"), rgb=ob["cameras"][CAMERA]["rgb"])
        write(
            path / "meta.json",
            dict(row=row, reset=digest(state(env, info)), geoms={str(geom): dict(name=name, pos=center)}),
        )


def fit(root, destination):
    output: dict[str, list] = {"small": [], "large": []}
    seen = set()
    for i in CALIBRATION:
        path = root / TASK.split("/")[1] / str(i)
        meta = read(path / "meta.json")
        if digest(meta["row"]) != digest(_record(TASK, i, "train")) or meta["reset"] in seen:
            raise ValueError("Mismatched or repeated training scene")
        seen.add(meta["reset"])
        (center,) = [g["pos"] for g in meta["geoms"].values() if str(g["name"]).endswith("_stop_button")]
        x, y, z = center
        with np.load(path / (CAMERA + ".npz"), allow_pickle=False) as frame:
            gray = cv2.cvtColor(frame["rgb"], cv2.COLOR_RGB2GRAY)
        face = rectified(gray, x)
        u, v = round((0.18 - y) / PITCH), round((1.15 - z) / PITCH)
        for size, l, t, w, h in (("small", 26, 37, 6, 6), ("large", 32, 44, 11, 11)):
            patch = face[v - t : v + h, u - l : u + w]
            if patch.shape != (t + h, l + w):
                raise ValueError("Incomplete appearance window")
            output[size].append(patch)
    destination.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(destination, **{name: np.stack(rows).astype("f2") for name, rows in output.items()})
    print("Training scenes", len(seen), "filter sha256", sha256(destination.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--capture", type=int)
    parser.add_argument("--destination", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    if args.capture is not None:
        capture(args.root, args.capture)
    else:
        fit(args.root, args.destination)
