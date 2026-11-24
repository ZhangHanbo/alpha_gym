"""Atomic on-disk contract for the dual-Franka composition dataset."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_VERSION = "causal_pybullet_dual_franka_composition_v2.2_native_fixedpoint_exact_state_sharded"
STATE_STORAGE_CONTRACT = "native_float64_arm_individual_finger_object_pose_velocity_v1"
EXACT_STATE_FIELDS = (
    "arm_qpos",
    "arm_qvel",
    "finger_qpos",
    "finger_qvel",
    "ee_pose_wxyz",
    "gripper_width_m",
    "object_pose_wxyz",
    "object_velocity",
)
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


def validate_trajectory_state_header(path: Path, *, frames: int) -> None:
    """Check mandatory exact-state arrays without decompressing trajectory bodies."""
    import zipfile

    expected_shapes = {
        "arm_qpos": (frames, 2, 7),
        "arm_qvel": (frames, 2, 7),
        "finger_qpos": (frames, 2, 2),
        "finger_qvel": (frames, 2, 2),
        "ee_pose_wxyz": (frames, 2, 7),
        "gripper_width_m": (frames, 2),
        "object_pose_wxyz": (frames, 9, 7),
        "object_velocity": (frames, 9, 6),
    }
    with zipfile.ZipFile(path) as archive:
        for key in EXACT_STATE_FIELDS:
            if key + ".npy" not in archive.namelist():
                raise ValueError(f"trajectory lacks exact individual-finger/native-state field: {key}")
            with archive.open(key + ".npy") as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError("unsupported native-state NPY header version")
            if dtype != np.dtype(np.float64) or not shape or shape[0] != frames:
                raise ValueError(f"trajectory exact state {key} must be float64 T+1")
            if shape != expected_shapes[key]:
                raise ValueError(f"trajectory {key} does not preserve the complete native state shape")
        key = "native_command_fixed_point"
        if key + ".npy" not in archive.namelist():
            raise ValueError("trajectory lacks mandatory per-action native command fixed-point evidence")
        with archive.open(key + ".npy") as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError("unsupported fixed-point evidence NPY header version")
        if dtype != np.dtype(np.bool_) or shape != (frames - 1,):
            raise ValueError("native command fixed-point evidence must be bool T")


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
