"""Atomic on-disk contract for the dual-Franka composition dataset."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

FORMAT_VERSION = "causal_pybullet_dual_franka_composition_v1.0_sharded"
SHARD_MANIFEST_VERSION = 1
CAMERA_NAMES = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
POLICY_VISIBLE_FIELDS = (
    "task",
    "history",
    "observation_reference",
    "proprioception",
)


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def shard_file_checksums(shard_dir: Path) -> dict[str, str]:
    files = sorted(path for path in shard_dir.rglob("*") if path.is_file() and path.name != "manifest.json")
    return {path.relative_to(shard_dir).as_posix(): sha256_file(path) for path in files}


def observation_reference(
    *,
    episode_id: str,
    trajectory: str,
    frame_index: int,
    scene_sha256: str,
) -> dict[str, Any]:
    """A complete deterministic RGB reference without an empty placeholder."""

    return {
        "episode_id": episode_id,
        "trajectory": trajectory,
        "frame_index": int(frame_index),
        "scene_sha256": scene_sha256,
        "camera_names": list(CAMERA_NAMES),
        "renderer": "dual_franka_tinyrenderer_umi_fisheye_v3",
        "materialization": "lazy_deterministic_state_rerender",
    }


__all__ = [
    "CAMERA_NAMES",
    "FORMAT_VERSION",
    "POLICY_VISIBLE_FIELDS",
    "SHARD_MANIFEST_VERSION",
    "atomic_write_json",
    "canonical_json_sha256",
    "observation_reference",
    "read_jsonl",
    "sha256_file",
    "shard_file_checksums",
    "write_jsonl",
]
