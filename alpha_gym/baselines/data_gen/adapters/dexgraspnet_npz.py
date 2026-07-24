"""DexGraspNet NPZ → alpha_gym Episode (single-step).

DexGraspNet is grasp-pose synthesis, not trajectory data. Each "episode"
is a single static configuration:
    object_id, hand_qpos (16-DoF for LEAP), object_pose, contact_points

We canonicalize as a 1-step Episode with action=hand_qpos and qpos=hand_qpos.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

from alpha_gym.baselines.dataset_io import Episode


def list_episodes(path: Path) -> List[Dict]:
    """Each .npz file under `path/` is one grasp config."""
    p = Path(path)
    if p.is_file():
        files = [p]
    else:
        files = sorted(p.glob("*.npz"))
    return [{"name": f.stem, "length": 1} for f in files]


def read_episode(path: Path, episode_index: int) -> Episode:
    p = Path(path)
    files = [p] if p.is_file() else sorted(p.glob("*.npz"))
    if episode_index >= len(files):
        raise IndexError(f"episode_index {episode_index} ≥ {len(files)} grasps")
    data = np.load(files[episode_index], allow_pickle=True)
    hand_qpos = np.asarray(data.get("hand_qpos", data.get("qpos")), dtype=np.float32).reshape(1, -1)
    return Episode(
        qpos=hand_qpos,
        action=hand_qpos,
        # DexGraspNet files carry no execution outcome — a synthesized grasp
        # pose is NOT a verified success. Leave unknown (None) rather than
        # fabricating True; the Recorder treats None as "unlabeled" and keeps
        # the episode.
        success=None,
        generation_method="ingest:dexgraspnet_npz",
        source=str(files[episode_index]),
        # Keep EVERY auxiliary array; large ones (contact maps, meshes) are
        # flattened like the rest — silently discarding them loses data.
        extras={
            k: np.asarray(data[k]).reshape(1, -1)
            for k in data.files
            if k not in ("hand_qpos", "qpos")
        },
    )
