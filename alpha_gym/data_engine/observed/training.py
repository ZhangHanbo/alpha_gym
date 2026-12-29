"""Causal examples from verified, diagnostic tool calls.

The native archive stays on the trusted side. Only input is passed to a
policy. The imitation target and action labels are for supervision; they
must never be concatenated into the model input.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from alpha_gym.collection.datasets.verify import frame_data
from alpha_gym.collection.rua.context import check_public

from .journal import digest
from .replay import audit, read_events
from .samples import examples


def _load(path: Path) -> list[dict]:
    with path.open("r", encoding="utf8") as f:
        return [json.loads(s) for s in f]


def decisions(
    episode: Path,
    trace: Path,
    *,
    withhold_fixed_camera: bool = False,
    expected_trace: str | None = None,
    expected_episode: str | None = None,
) -> Iterator[dict]:
    """Validate first, then emit one supervised decision at a time.

    Read immutable training-pilot snapshots, never a live recorder directory.
    Optional roots are supplied by the dataset owner, not the source record.
    The pilot uses public RGB even on RGB-D profiles, so only consumed channels
    are exposed here. Zero-step tools retain an empty (0,7) action label.
    """
    report = audit(episode, trace, withhold_fixed_camera=withhold_fixed_camera, expected=expected_trace)
    if expected_episode is not None and expected_episode != report["id"]:
        raise ValueError("untrusted episode identifier")
    events = read_events(trace, profile=report["profile"], steps=report["steps"], expected=report["trace"])
    public = episode / "public"
    states = _load(public / "observations.jsonl")
    applied = _load(public / "actions.jsonl")
    windows = examples(events)
    cache: dict = {}
    for sample in windows:
        start, end = sample["span"]
        observation = sample["input"]["observation"]
        state = states[start]
        if (
            observation["step"] != start
            or state["step"] != start
            or digest(state["instruction"]) != observation["request"]
            or digest(state["proprioception"]) != observation["sensors"]
        ):
            raise ValueError("observation binding changed")
        images = {}
        with frame_data(public, state["frame"], cache=cache) as rgb:
            for camera, root in observation["images"].items():
                pixels = rgb[camera].copy()
                if (
                    pixels.dtype != np.uint8
                    or pixels.ndim != 3
                    or pixels.shape[2] != 3
                    or hashlib.sha256(pixels.tobytes()).hexdigest() != root
                ):
                    raise ValueError("frame identity changed")
                images[camera] = pixels
        visible = {
            "instruction": state["instruction"],
            "proprioception": json.loads(json.dumps(state["proprioception"], allow_nan=False)),
            "rgb": images,
            "history": sample["input"]["history"],
        }
        check_public(visible, report["profile"])
        action = np.asarray([a["action"] for a in applied[start:end]], dtype=np.float64)
        if not action.size and start == end:
            action = action.reshape(0, 7)
        if action.shape != (end - start, 7) or not np.isfinite(action).all():
            raise ValueError("invalid supervised action slice")
        yield {"input": visible, "target": sample["target"], "actions": action, "span": (start, end)}
