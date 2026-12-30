"""Optional bridge to alpha_agent's Rigo demonstration reader and single-tool SFT format."""

from __future__ import annotations

import os
import shutil
import tempfile
from importlib import import_module
from pathlib import Path

import numpy as np

from ..recording.space import check_space
from ..util import encode
from .dataset import Dataset


def _depth_image(camera):
    """Metric depth PNG. R and G store millimetres, B marks validity. The .rua source remains lossless."""
    d = camera["depth"]
    valid = np.isfinite(d) & (d > 0) & (d <= 65.535)
    if "depth_valid" in camera:
        valid &= camera["depth_valid"]
    mm = np.rint(np.where(valid, d, 0) * 1000).astype(np.uint16)
    return np.stack([mm >> 8, mm & 255, valid * 255], axis=-1).astype(np.uint8)


def _observation(obs, robot):
    views = {}
    calibration = {}
    for name, camera in obs["cameras"].items():
        frame = camera.get("frame")
        views[name] = dict(rgb=camera["rgb"], frame=frame)
        if "depth" in camera:
            label = f"{name}_depth_mm"
            if label in obs["cameras"]:
                raise ValueError("Depth view would shadow a real camera")
            views[label] = dict(rgb=_depth_image(camera), frame=frame)
            calibration[name] = dict(
                intrinsics=camera["intrinsics"].tolist(),
                extrinsics=camera["extrinsics"].tolist(),
                frame=frame,
            )
    platform = dict(name=robot)
    if calibration:
        platform.update(calibration=calibration, depth_mm="256*R+G where B=255. B=0 is invalid.")
    return dict(
        id=f"obs-{obs['step']}",
        instruction=obs["instruction"],
        cameras=views,
        robot=platform,
        proprio=obs["proprioception"],
    )


def demonstration(episode):
    """Return one example per issued root decision. Never relabel a nested call as a decision."""
    for sample in episode.decisions(history_limit=0):
        model_input, target = sample["input"], sample["target"]
        if len(target["calls"]) != 1:
            raise ValueError(
                "Rigo only accepts one root call per turn. Use the .rua reader for multi-call decisions"
            )
        request = target["calls"][0]
        call = dict(tool=request["tool"], args=request["arguments"])
        observation = model_input["observation"]
        [outcome] = episode.outcomes(sample["decision_id"])
        post = outcome["result"]
        receipt = dict(
            status=post["status"],
            controls=outcome["end_step"] - observation["step"],
            observation_id=f"obs-{outcome['end_step']}",
            evidence=post,
        )
        if post.get("reason"):
            receipt["reason"] = post["reason"]
        # The explicitly labelled annotation is a supervised output, never prompt context.
        annotation = encode({k: target[k] for k in ("source", "plan", "evidence", "rationale")})
        yield dict(
            observation=_observation(observation, episode.robot),
            tools=model_input["tools"],
            call=call,
            receipt=receipt,
            thinking=annotation,
        )


def export_rigo(root, output, *, require_published=False):
    """Materialize the RGB-only transport used by Rigo. Read every image back before committing."""
    try:
        api = import_module("alpha_agent.rigo.learn.dataset")
    except ImportError as exc:
        raise RuntimeError(
            "The optional Rigo export needs alpha_agent.rigo.learn.dataset on PYTHONPATH"
        ) from exc
    dataset = Dataset(root, require_published=require_published)
    target = Path(output).resolve()
    if target.exists() or target.is_relative_to(Path(root).resolve()):
        raise ValueError("Choose a new demonstration directory outside the training set")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".rigo-", dir=target.parent))
    try:
        for i in range(len(dataset)):
            check_space(temp)
            with dataset.open(i) as episode:
                api.write_demonstration(temp, f"rua-{dataset.digest}-{i}", list(demonstration(episode)))
        episodes, checksum, store = api.read_demonstrations(temp)
        count = 0
        limit = 0
        for turns in episodes:
            api.image_references(turns)
            for turn in turns:
                obs = api.unpack_observation(turn["observation"], store)
                limit = max(limit, len(obs["cameras"]))
                count += 1
        if len(episodes) != len(dataset) or count != dataset.summary()["decisions"]:
            raise ValueError("Incomplete Rigo demonstration set")
        if target.exists():
            raise FileExistsError(target)
        os.rename(temp, target)
        return dict(
            episodes=len(episodes),
            decisions=count,
            profile=dataset.profile,
            sha256=checksum,
            camera_limit=limit,
            path=str(target),
            source=dataset.digest,
        )
    finally:
        if temp.exists():
            shutil.rmtree(temp)
