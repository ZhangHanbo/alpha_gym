"""Check a public RUA export in data readers without a simulator or a model."""

from __future__ import annotations

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np

from alpha_gym.data_engine.rua import Dataset


def _cameras(recorded, observed):
    expected = set()
    depth_views = 0
    for name, raw in recorded.items():
        expected.add(name)
        frame = observed[name]
        if frame["frame"] != raw.get("frame") or not np.array_equal(raw["rgb"], frame["rgb"]):
            raise ValueError("Rigo view differs from the source image")
        if "depth" not in raw:
            continue
        plane = raw["depth"]
        key = name + "_depth_mm"
        expected.add(key)
        pixels = observed[key]["rgb"]
        if pixels.dtype != np.uint8 or pixels.shape != (*plane.shape, 3):
            raise ValueError("Invalid metric-depth image")
        mm = 256 * pixels[..., 0].astype(np.int32) + pixels[..., 1]
        valid = np.isfinite(plane) & (plane > 0) & (plane <= 65.535)
        if "depth_valid" in raw:
            valid &= raw["depth_valid"]
        if (
            observed[key]["frame"] != raw.get("frame")
            or not np.array_equal(pixels[..., 2], np.where(valid, 255, 0))
            or np.any(mm[~valid])
            or not np.array_equal(mm[valid], np.rint(plane[valid] * 1000))
        ):
            raise ValueError("Rigo depth or validity differs from the observation")
        depth_views += 1
    if not expected or set(observed) != expected:
        raise ValueError("Missing or unexpected Rigo views")
    return depth_views


def _source_turns(api, output, digest, index):
    # Rigo enumerates content-addressed row names. Their sort order is unrelated
    # to the original .rua indices. Check the row identity before comparing pixels.
    case = f"rua-{digest}-{index}"
    path = output / api.demonstration_row_path(case)
    return api.read_demonstration_row(path, case_id=case)["turns"]


def _rigo(dataset, output):
    from alpha_gym.collection.rua.rigo import export_rigo

    api = import_module("alpha_agent.rigo.learn.dataset")
    parser = import_module("alpha_agent.rigo.drivers.vlm.parsing")
    result = export_rigo(dataset.root, output)
    episodes, checksum, store = api.read_demonstrations(output)
    if len(episodes) != len(dataset) or checksum != result["sha256"]:
        raise ValueError("Rigo dataset identity changed")
    decisions = images = depth_views = 0
    for index in range(len(dataset)):
        turns = _source_turns(api, output, dataset.digest, index)
        with dataset.open(index) as episode:
            for step, (sample, turn) in enumerate(
                zip(episode.decisions(history_limit=0), turns, strict=True)
            ):
                before = sample["input"]["observation"]
                (request,) = sample["target"]["calls"]
                actual = parser.parse_response(turn["response"], step)
                if actual != {"tool": request["tool"], "args": request["arguments"], "id": f"turn-{step}"}:
                    raise ValueError("Turn changed in the Rigo response parser")
                visible = api.unpack_observation(turn["observation"], store)
                if before["instruction"] != visible["instruction"]:
                    raise ValueError("Instruction mismatch")
                depth_views += _cameras(before["cameras"], visible["cameras"])
                decisions += 1
                images += len(visible["cameras"])
    return dict(sha256=checksum, decisions=decisions, rgb=images - depth_views, depth_mm=depth_views)


def verify(root: Path, *, rigo: Path | None = None, torch_batches: bool = False) -> dict:
    dataset = Dataset(root)
    report = dataset.verify()
    widths = set()
    steps = 0
    for batch in dataset.samples("actions", window=16):
        actions = batch["target"]
        if actions.ndim != 2 or not 1 <= len(actions) <= 16 or not np.isfinite(actions).all():
            raise ValueError("Invalid native action labels")
        widths.add(actions.shape[1])
        steps += len(actions)
    if not widths or steps != report["steps"]:
        raise ValueError("Action labels do not cover the episode")
    result = dict(dataset=report, controls=steps, dimensions=sorted(widths))
    if torch_batches:
        from alpha_gym.collection.rua.actions import batches
        from tools.rua.check_training import _check_windows

        result["torch"] = _check_windows(
            batches(dataset, batch_size=4, horizon=16), dataset.samples("actions", window=16)
        )
    if rigo is not None:
        result["rigo"] = _rigo(dataset, rigo)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("training", type=Path)
    cli.add_argument("--rigo", type=Path, help="New Rigo demo directory, outside the public snapshot")
    cli.add_argument("--torch-batches", action="store_true", help="Check per-action masks and values")
    args = cli.parse_args()
    result = verify(args.training, rigo=args.rigo, torch_batches=args.torch_batches)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
