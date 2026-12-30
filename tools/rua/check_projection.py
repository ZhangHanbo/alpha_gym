"""Validate the public RUA → Rigo projection against source decisions, including packed depth."""

from __future__ import annotations

import json
from collections import Counter
from importlib import import_module

import numpy as np

from alpha_gym.data_engine.util import encode


def _depth(source, pixels):
    """Independently decode the transport and check validity and metric precision."""
    d = source["depth"]
    if pixels.shape != (*d.shape, 3) or pixels.dtype != np.uint8:
        raise ValueError("Invalid depth image")
    valid = (d > 0) & (d <= 65.535) & np.isfinite(d)
    if "depth_valid" in source:
        valid &= source["depth_valid"]
    millimetres = pixels[..., 0].astype(np.int32) * 256 + pixels[..., 1]
    if not np.array_equal(pixels[..., 2], valid * 255) or millimetres[~valid].any():
        raise ValueError("Depth mask differs from source")
    error = np.abs(millimetres[valid] - 1000 * d[valid].astype(np.float64))
    worst = float(error.max(initial=0))
    # The input may be float32. Its product with 1000 can round by <0.004 mm.
    if worst > 0.505:
        raise ValueError("Depth image exceeds millimetre rounding error")
    return int(valid.sum()), worst


def _images(obs, restored, counts):
    calibration = {}
    worst = 0.0
    names = []
    for name, camera in obs["cameras"].items():
        names.append(name)
        view = restored[name]
        pixels = view["rgb"]
        if (
            view["frame"] != camera.get("frame")
            or pixels.dtype != np.uint8
            or not np.array_equal(pixels, camera["rgb"])
        ):
            raise ValueError("Public camera changed during export")
        counts["rgb_images"] += 1
        counts["camera_bytes"] += pixels.nbytes
        if "depth" not in camera:
            continue
        names.append(f"{name}_depth_mm")
        depth = restored[names[-1]]
        if depth["frame"] != view["frame"]:
            raise ValueError("Depth and RGB frames differ")
        valid, error = _depth(camera, depth["rgb"])
        worst = max(worst, error)
        counts["depth_images"] += 1
        counts["depth_valid"] += valid
        counts["depth_invalid"] += camera["depth"].size - valid
        counts["camera_bytes"] += depth["rgb"].nbytes
        calibration[name] = {
            "intrinsics": camera["intrinsics"],
            "extrinsics": camera["extrinsics"],
            "frame": camera.get("frame"),
        }
    if not names or list(restored) != names:
        raise ValueError("Dropped, added or reordered public views")
    return calibration, worst


def _turn(episode, sample, turn, restored, counts):
    model_input, target = sample["input"], sample["target"]
    obs = model_input["observation"]
    calibration, worst = _images(obs, restored["cameras"], counts)
    robot = {"name": episode.robot}
    if calibration:
        robot.update(calibration=calibration, depth_mm="256*R+G where B=255. B=0 is invalid.")
    meta = dict(
        id=f"obs-{obs['step']}", instruction=obs["instruction"], proprio=obs["proprioception"], robot=robot
    )
    if encode(meta) != encode({k: v for k, v in restored.items() if k != "cameras"}):
        raise ValueError("Public observation fields differ")
    [root] = target["calls"]
    [outcome] = episode.outcomes(sample["decision_id"])
    expected = {"tool": root["tool"], "args": root["arguments"]}
    evidence = outcome["result"]
    receipt = dict(
        status=evidence["status"],
        evidence=evidence,
        observation_id=f"obs-{outcome['end_step']}",
        controls=outcome["end_step"] - obs["step"],
    )
    if evidence.get("reason"):
        receipt["reason"] = evidence["reason"]
    annotation = {k: target[k] for k in ("source", "plan", "evidence", "rationale")}
    if (
        set(turn) != {"observation", "tools", "response", "call", "receipt", "thinking"}
        or encode(expected) != encode(turn["call"])
        or encode(expected) != encode(json.loads(turn["response"]))
        or encode(model_input["tools"]) != encode(turn["tools"])
        or encode(receipt) != encode(turn["receipt"])
        or encode(annotation) != turn["thinking"]
    ):
        raise ValueError("Exported schema, call, annotation or receipt differs from source")
    counts["controls"] += receipt["controls"]
    counts["decisions"] += 1
    return worst


def check_projection(dataset, path, bridge):
    """Read back by case identity, since Rigo orders examples by filename hash."""
    api = import_module("alpha_agent.rigo.learn.dataset")
    data, checksum, store = api.read_demonstrations(path)
    if len(data) != len(dataset) or checksum != bridge["sha256"] or dataset.digest != bridge["source"]:
        raise ValueError("Wrong Rigo export or source")
    counts = Counter(rgb_images=0, depth_images=0, depth_invalid=0, depth_valid=0)
    worst = 0.0
    for index in range(len(dataset)):
        key = f"rua-{dataset.digest}-{index}"
        row = api.read_demonstration_row(path / api.demonstration_row_path(key), key)
        if row.get("context_turns", 0):
            raise ValueError("Unexpected unsupervised decisions")
        with dataset.open(index) as episode:
            for sample, turn in zip(episode.decisions(history_limit=0), row["turns"], strict=True):
                restored = api.unpack_observation(turn["observation"], store)
                if len(restored["cameras"]) != len(turn["observation"]["cameras"]):
                    raise ValueError("Duplicate camera names")
                worst = max(worst, _turn(episode, sample, turn, restored, counts))
    summary = dataset.summary()
    if counts["controls"] != summary["steps"] or counts["decisions"] != summary["decisions"]:
        raise ValueError("Projection does not cover the source")
    return dict(counts, max_depth_error_mm=worst)


def main():
    """Recheck an existing training run without optimizing another checkpoint."""
    import argparse
    from pathlib import Path

    from alpha_gym.data_engine.rua.dataset import Dataset
    from alpha_gym.data_engine.util import read

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_set", type=Path)
    parser.add_argument("fit", type=Path)
    args = parser.parse_args()
    report = read(args.fit / "verified.json")
    source = Dataset(args.training_set)
    if source.summary() != report["source"]:
        raise ValueError("Mismatched public training set")
    result = check_projection(source, args.fit / "demonstrations", report["projection"])
    encoded = report["rigo"]["inputs"]
    if (
        encoded["source"] != report["projection"]["sha256"]
        or encoded["images"] != result["rgb_images"] + result["depth_images"]
        or encoded["depth_images"] != result["depth_images"]
        or encoded["decisions"] != result["decisions"]
        or encoded["verified_camera_bytes"] != result["camera_bytes"]
        or report.get("roundtrip", result) != result
    ):
        raise ValueError("Missing or different full native-pixel training check")
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
