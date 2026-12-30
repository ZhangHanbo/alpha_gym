"""Fit translation-invariant appearance filters using training pilot zero only."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from alpha_gym.data_engine.harness.adapters.groceries import GOODS, HOLD_STEPS, name_of
from alpha_gym.data_engine.harness.adapters.grocery_rgb import WEIGHTS, basis, signature
from alpha_gym.data_engine.privileged.groceries import binding
from alpha_gym.data_engine.rua.dataset import file_hash
from alpha_gym.data_engine.tasks.manifest import _record
from alpha_gym.data_engine.tasks.upstream import references
from alpha_gym.data_engine.util import digest, encode, read
from tools.rua.collect_pilots import SETTLED, VERSION, _basket


def _read(folder, ref, ordinal=0, *, settled=False):
    item = read(folder / "private.json")
    if (
        item.pop("sha256") != digest(item)
        or item.get("schema") != (SETTLED if settled else VERSION)
        or item.get("observation_step", 0) != (HOLD_STEPS if settled else 0)
        or type(ordinal) is not int
        or ordinal not in (0, 1)
        or (settled and (ordinal != 0 or not _basket(ref) or item["audit"].get("unstable_reset")))
        or item["row"] != _record(ref, ordinal, "train")
        or item["row"]["role"] != "pilot"
        or not item["audit"]["safe"]
        or not item["audit"]["cross_edition_checked"]
        or item["observation"] != file_hash(folder / "observation.npz")
    ):
        raise ValueError("Use unmodified training pilots only")
    with np.load(folder / "observation.npz", allow_pickle=False) as data:
        return item, {k: v for k, v in data.items()}


def _kernel(frame, labels, ident):
    y, x = np.nonzero(labels == ident)
    if len(y) < 16:
        return None
    low = np.maximum([x.min() - 1, y.min() - 1], 0)
    x0, y0 = low
    rgb = frame[y0 : y.max() + 2, x0 : x.max() + 2].copy()
    mask = np.zeros(rgb.shape[:2], np.uint8)
    mask[y - y0, x - x0] = 1
    # One ring captures the material boundary of visually similar packages.
    mask = np.asarray(cv2.dilate(mask, np.ones((3, 3), np.uint8)), dtype=np.uint8)
    rgb[mask == 0] = 0
    return np.dstack([rgb, mask]), low


def _fit(records, all_kernels):
    signatures = []
    uv = []
    points = []
    seen = set()
    bank = defaultdict(list)
    heights = defaultdict(list)
    for item, frame, table in records:
        rgb = frame["rgb"]
        signatures.append(signature(rgb))
        pose = np.linalg.inv(frame["extrinsics"])
        for key, v in item["bodies"].items():
            if not key.endswith("_1_main"):
                continue
            label = key.removesuffix("_1_main")
            name = name_of(label)
            if name not in (*GOODS, "basket"):
                continue
            if label == "new_salad_dressing":
                # The free body is empty. Its welded child owns the visible
                # surface and collision boxes, with a shared horizontal centre.
                v = item["bodies"]["new_salad_dressing_1_sald_dressing_body"]
            kernel = _kernel(rgb, frame["labels"], v["id"])
            if kernel is None:
                continue
            pixels, top_left = kernel
            xyz = np.r_[v["position"][:2], table]
            homogeneous = frame["intrinsics"] @ (pose @ np.r_[xyz, 1])[:3]
            center = homogeneous[:2] / homogeneous[2] - 0.5
            uv.append(center)
            points.append(xyz)
            upper = []
            for geom in v["geoms"].values():
                rotation = np.array(geom["rotation"]).reshape(3, 3)
                a = np.array(geom["bounds"])
                upper.append(geom["position"][2] + rotation[2] @ a[:3] + np.abs(rotation[2]) @ a[3:])
            heights[label].append(max(upper) - table)
            offset = (center - top_left).round(4).tolist()
            identity = (label, pixels.tobytes(), tuple(offset))
            if identity in seen:
                continue
            seen.add(identity)
            tag = f"k{len(all_kernels)}"
            bank[name].append(dict(key=tag, offset=offset, appearance=label))
            all_kernels[tag] = pixels
    phi = np.stack([basis(p) for p in uv])
    matrix = np.linalg.lstsq(phi, points, rcond=None)[0]
    errors = np.linalg.norm(phi @ matrix - points, axis=1)
    if errors.max() > 0.003 or len(uv) < 12:
        raise ValueError("Camera family needs additional calibration observations")
    return dict(
        background=np.median(signatures, axis=0).round(2).tolist(),
        regression=matrix.round(9).tolist(),
        workspace_rows=[round(float(np.min(uv, axis=0)[1]) - 17), round(float(np.max(uv, axis=0)[1]) + 17)],
        heights={k: round(float(np.median(v)), 5) for k, v in heights.items()},
        filters=bank,
    )


def fit(root, output, *, settled_root):
    groups = defaultdict(list)
    count = 0
    for ref in references("libero_classic") + references("libero_pro"):
        target = binding(ref)
        if target is None:
            continue
        tray = target[1] == "wooden_tray_1_main"
        settled = not tray
        directory = settled_root if settled else root
        item, frame = _read(directory / ref / "0", ref, settled=settled)
        # Measure the plane in the same camera frame that contains the label.
        basket = item["bodies"][target[1]]
        height = float(basket["position"][2] + (0.0018 if tray else 0.007))
        key = tuple(frame["extrinsics"].round(3).ravel())
        groups[key].append((item, frame, height))
        count += 1
    filters: dict[str, np.ndarray] = {}
    params = [_fit(group, filters) for group in groups.values()]
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, groups=encode(params), **filters)
    return dict(pilots=count, families=len(groups), kernels=len(filters), sha256=file_hash(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--settled-root", type=Path, required=True, help="Step-six basket pilot 0 for each edition"
    )
    parser.add_argument("--output", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    print(encode(fit(args.root, args.output, settled_root=args.settled_root)))
