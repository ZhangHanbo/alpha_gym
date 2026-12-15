"""Convert the confirmed prefix of a take to a training episode without running a simulator."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from alpha_gym.baselines.dataset_io import AlphaGymDataset, Episode

from .bundle import confirmed_steps, read_manifest


def _rows(archive, name):
    if name in archive.namelist():
        with archive.open(name) as stream:
            for line in stream:
                if line.endswith(b"\n"):
                    yield json.loads(line)


def _vector(data, path=""):
    """Flatten native proprioception consistently, preserving the key paths."""
    if isinstance(data, dict):
        for key in sorted(data):
            yield from _vector(data[key], f"{path}.{key}".lstrip("."))
    elif isinstance(data, list):
        for index, item in enumerate(data):
            yield from _vector(item, f"{path}[{index}]")
    elif type(data) in (int, float) and np.isfinite(data):
        yield path, data
    else:
        raise ValueError(f"Missing or non-numeric state at {path}.")


def _frame_index(archive, count):
    # A row describes the observation BEFORE its command. Use the last view
    # recorded at that exact state. Never present an older image as current.
    frames: dict[str, dict[int, dict]] = {}
    for item in _rows(archive, "frames.jsonl"):
        if re.fullmatch(r"frames/[0-9]{8}\.jpg", item["path"]) and 0 <= item["step"] < count:
            frames.setdefault(item["camera"], {})[item["step"]] = item
    return frames


def _decode_camera(archive, rows, count):
    from PIL import Image

    images = None
    for index, row in rows.items():
        with archive.open(row["path"]) as stream, Image.open(stream, formats=("JPEG",)) as image:
            pixels = np.asarray(image.convert("RGB"))
        if images is None:
            images = np.zeros((count, *pixels.shape), dtype=np.uint8)
        if images.shape[1:] != pixels.shape:
            raise ValueError("Recorded image dimensions changed during the take.")
        images[index] = pixels
    return images


def _episode(archive, manifest, *, allow_partial, camera):
    if manifest["state"] == "partial" and not allow_partial:
        raise ValueError("Partial take. Explicitly opt in to export only the confirmed prefix.")
    identity = manifest["identity"]
    spec = manifest["actionSpec"]
    reset = identity.get("verifiedReset", {})
    count = manifest["steps"]
    if not count:
        raise ValueError("A training episode needs at least one confirmed step.")
    instructions = {
        row["runId"]: row.get("instruction", row.get("text", ""))
        for row in _rows(archive, "events.jsonl")
        if row.get("type") == "instruction" and row.get("runId")
    }
    ticks = list(confirmed_steps(archive, manifest))
    states = []
    actions = []
    applied = []
    outcomes = []
    clock = []
    labels = None
    last = manifest["initial"]
    for intent, receipt in ticks:
        action = intent["action"]
        if any(action.get(field) != spec.get(field) for field in ("contract", "frame", "dtype")):
            raise ValueError("Cannot mix action contracts within a training episode.")
        before = intent.get("before") or last
        fields = dict(_vector(before["proprioception"]))
        if labels is None:
            labels = list(fields)
        if not fields or list(fields) != labels:
            raise ValueError("The proprioception fields changed during the take.")
        states.append(list(fields.values()))
        actions.append(action["values"])
        applied.append(receipt.get("applied"))
        outcomes.append(receipt["outcome"])
        clock.append(before.get("sim_time"))
        last = receipt["after"]
    action_array = np.asarray(actions, dtype=spec["dtype"])
    if action_array.shape != (count, *spec["shape"]) or not np.isfinite(action_array).all():
        raise ValueError("The take contains invalid native actions.")
    wall_time = np.asarray([intent["timestamp"] for intent, _ in ticks])
    if all(t is not None for t in clock):
        timestamps = np.asarray(clock, dtype=float)
        basis = "sim_time"
    elif reset.get("control_dt"):
        timestamps = np.arange(count) * reset["control_dt"]
        basis = "control_dt"
    else:
        timestamps = wall_time - manifest["createdAt"]
        basis = "wall_time"
    sources = [intent["source"] for intent, _ in ticks]
    extras = {
        "step": np.arange(1, count + 1),
        "source": np.asarray(sources),
        "run_id": np.asarray([i.get("runId") or "" for i, _ in ticks]),
        "instruction": np.asarray([instructions.get(i.get("runId"), "") for i, _ in ticks]),
        "requested_at": wall_time,
        "confirmed_at": np.asarray([r["timestamp"] for _, r in ticks]),
        "applied_available": np.asarray([a is not None for a in applied]),
        "applied_json": np.asarray([json.dumps(a, allow_nan=False, separators=(",", ":")) for a in applied]),
        "outcome_json": np.asarray([json.dumps(o, allow_nan=False, separators=(",", ":")) for o in outcomes]),
        "truncated": np.asarray([o.get("truncated", False) for o in outcomes], dtype=bool),
    }
    if all(a is not None for a in applied) and len({a["contract"] for a in applied}) == 1:
        extras["applied_action"] = np.asarray([a["values"] for a in applied])
        if all(a.get("motorCommand") is not None for a in applied):
            extras["motor_command"] = np.asarray([a["motorCommand"] for a in applied])
    frames = _frame_index(archive, count)
    for name, rows in frames.items():
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name):
            raise ValueError("Invalid camera identifier.")
        extras[f"{name}.available"] = np.asarray([i in rows for i in range(count)])
        extras[f"{name}.path"] = np.asarray([rows.get(i, {}).get("path", "") for i in range(count)])
        extras[f"{name}.timestamp"] = np.asarray(
            [rows.get(i, {}).get("timestamp", 0.0) for i in range(count)]
        )
    images = {}
    if camera is not None:
        if camera not in frames:
            raise ValueError("Choose a camera with recorded pre-action frames.")
        images[camera] = _decode_camera(archive, frames[camera], count)
    successes = [o.get("success") for o in outcomes]
    rewards = [o.get("reward") for o in outcomes]
    episode = Episode(
        qpos=np.asarray(states, dtype=np.float64),
        action=action_array,
        timestamps=timestamps,
        extras=extras,
        rgbs=images,
        task_id=identity["taskId"],
        embodiment=identity["envId"],
        language_instruction=manifest["initial"].get("instruction"),
        sim_backend=reset.get("backend"),
        seed=reset.get("seed"),
        source=manifest["id"],
        generation_method="interactive",
        success=successes[-1],
        terminated=np.asarray([o["terminated"] for o in outcomes], dtype=bool),
        successes=None if None in successes else np.asarray(successes, dtype=bool),
        rewards=None if None in rewards else np.asarray(rewards, dtype=float),
    )
    metadata = {
        "schema": "alpha_gym_episode/v1",
        "identity": identity,
        "actionSpec": spec,
        "timeBasis": basis,
        "stateFields": labels,
        "cameras": list(frames),
        "takeId": manifest["id"],
        "partial": manifest["state"] == "partial",
    }
    return episode, metadata


def load_episode(bundle, *, allow_partial=False, camera=None) -> Episode:
    """Load an offline Episode, optionally decoding one camera with a validity mask."""
    with ZipFile(bundle) as archive:
        return _episode(archive, read_manifest(archive), allow_partial=allow_partial, camera=camera)[0]


def export_episode(bundle, output, *, allow_partial=False, camera=None, dataset=False):
    with ZipFile(bundle) as archive:
        ep, metadata = _episode(archive, read_manifest(archive), allow_partial=allow_partial, camera=camera)
    if dataset:
        if Path(output).exists() and any(Path(output).iterdir()):
            raise ValueError("Choose a new or empty dataset directory.")
        dt = metadata["identity"].get("verifiedReset", {}).get("control_dt")
        if dt is None and ep.length > 1 and metadata["timeBasis"] == "sim_time":
            dt = float(np.median(np.diff(ep.timestamps)))
        ds = AlphaGymDataset(
            Path(output), meta={"recording": metadata}, fps=max(1, round(1 / dt)) if dt else 30
        )
        ds.add(ep)
        ds.save()
        return
    arrays = {
        key: getattr(ep, key)
        for key in ("qpos", "action", "timestamps", "terminated", "successes", "rewards")
        if getattr(ep, key) is not None
    }
    arrays.update(ep.extras)
    arrays.update({f"{name}.rgb": frames for name, frames in ep.rgbs.items()})
    arrays["metadata"] = np.asarray(json.dumps(metadata, allow_nan=False))
    arrays["task_instruction"] = np.asarray(ep.language_instruction or "")
    with Path(output).open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--allow-partial", action="store_true", help="Export a recovered confirmed prefix")
    parser.add_argument("--camera", help="Decode this camera into aligned RGB plus a validity mask")
    parser.add_argument(
        "--dataset", action="store_true", help="Write an AlphaGymDataset directory instead of NPZ"
    )
    args = parser.parse_args()
    try:
        export_episode(
            args.bundle,
            args.output,
            allow_partial=args.allow_partial,
            camera=args.camera,
            dataset=args.dataset,
        )
    except (BadZipFile, KeyError, TypeError, ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
