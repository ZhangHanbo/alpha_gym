"""LIBERO HDF5 → alpha_gym Episode.

LIBERO ships per-task HDF5 files at e.g.
    third_party/LIBERO/datasets/libero_spatial/pick_up_*.hdf5

Schema (LIBERO v1):
    /data/demo_<i>/obs/<cam>_rgb       (T, H, W, 3) uint8
    /data/demo_<i>/obs/<cam>_depth     (T, H, W) float32
    /data/demo_<i>/obs/joint_states    (T, n) float32
    /data/demo_<i>/obs/gripper_states  (T, 1) float32
    /data/demo_<i>/actions             (T, 7) float32
    /data/demo_<i>/dones               (T,) bool
    /data/demo_<i>/rewards             (T,) float32

Plus root-level attrs:
    bddl_file_name (relative to LIBERO/libero/libero/bddl_files)
    language_instruction (if present)

We extract only the keys we know how to canonicalize; everything else is
preserved under ``Episode.extras``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from alpha_gym.baselines.dataset_io import Episode


def _import_h5py():
    try:
        import h5py  # type: ignore
        return h5py
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "LIBERO HDF5 adapter requires `h5py`. Install with `pip install h5py`."
        ) from exc


def list_episodes(path: Path) -> List[Dict]:
    """Preview episode count + per-episode length without loading frames."""
    h5py = _import_h5py()
    out: List[Dict] = []
    with h5py.File(str(path), "r") as f:
        data = f["data"]
        for name in sorted(data.keys()):
            grp = data[name]
            length = int(grp["actions"].shape[0])
            out.append({"name": name, "length": length})
    return out


def read_episode(path: Path, episode_index: int) -> Episode:
    """Load demo_<i> from a LIBERO HDF5 into an `Episode`."""
    h5py = _import_h5py()
    with h5py.File(str(path), "r") as f:
        data = f["data"]
        names = sorted(data.keys())
        if episode_index >= len(names):
            raise IndexError(f"episode_index {episode_index} ≥ {len(names)} demos in {path}")
        grp = data[names[episode_index]]
        action = np.asarray(grp["actions"][...], dtype=np.float32)

        obs_grp = grp["obs"] if "obs" in grp else grp.get("obs/obs", grp)
        # Joint states / proprio
        if "joint_states" in obs_grp:
            qpos = np.asarray(obs_grp["joint_states"][...], dtype=np.float32)
        elif "robot0_joint_pos" in obs_grp:
            qpos = np.asarray(obs_grp["robot0_joint_pos"][...], dtype=np.float32)
        else:
            qpos = np.zeros((action.shape[0], 0), dtype=np.float32)

        gripper: Optional[np.ndarray] = None
        if "gripper_states" in obs_grp:
            g = np.asarray(obs_grp["gripper_states"][...], dtype=np.float32)
            gripper = g.reshape(-1) if g.ndim > 1 else g

        # Camera streams
        rgbs: Dict[str, np.ndarray] = {}
        depths: Dict[str, np.ndarray] = {}
        for k in obs_grp.keys():
            if k.endswith("_rgb"):
                cam = k[: -len("_rgb")]
                rgbs[cam] = np.asarray(obs_grp[k][...], dtype=np.uint8)
            elif k.endswith("_depth"):
                cam = k[: -len("_depth")]
                depths[cam] = np.asarray(obs_grp[k][...], dtype=np.float32)

        rewards = np.asarray(grp["rewards"][...], dtype=np.float32) if "rewards" in grp else None
        terminated = np.asarray(grp["dones"][...], dtype=bool) if "dones" in grp else None

        # Episode-level
        instruction = (
            _attr(grp, "language_instruction")
            or _attr(f, "language_instruction")
            or _attr(f["data"], "language_instruction")
        )
        bddl = _attr(f, "bddl_file_name") or _attr(f["data"], "bddl_file_name")

        # Promote primary camera (agentview by convention) to ep.rgb
        primary_rgb = None
        if "agentview" in rgbs:
            primary_rgb = rgbs.pop("agentview")
        elif rgbs:
            primary_cam = sorted(rgbs.keys())[0]
            primary_rgb = rgbs.pop(primary_cam)

        ep = Episode(
            qpos=qpos,
            action=action,
            rgb=primary_rgb,
            rgbs=rgbs,
            depths=depths,
            gripper=gripper,
            rewards=rewards,
            terminated=terminated,
            success=bool(terminated[-1]) if terminated is not None and len(terminated) else None,
            language_instruction=instruction,
            generation_method="ingest:libero_hdf5",
            source=str(path),
        )
        if bddl:
            ep.extras["bddl_file_name"] = np.array([bddl] * action.shape[0])
        return ep


def _attr(g, key: str) -> Optional[str]:
    if hasattr(g, "attrs") and key in g.attrs:
        v = g.attrs[key]
        return v.decode() if isinstance(v, bytes) else str(v)
    return None
