"""RoboCasa robomimic HDF5 → alpha_gym Episode.

RoboCasa demos use the robomimic schema:
    /data/demo_<i>/states           (T, sim_state_dim)
    /data/demo_<i>/actions          (T, action_dim)
    /data/demo_<i>/obs/<key>        per-key arrays (rgb, depth, robot0_joint_pos, ...)
    /data/demo_<i>/dones, /rewards

Robot is robosuite-side; the sim_state column is robosuite-specific. We
extract proprio + cameras and leave the raw `states` blob in extras for
roundtrip replay.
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
        raise ImportError("robocasa adapter requires `h5py`") from exc


def list_episodes(path: Path) -> List[Dict]:
    h5py = _import_h5py()
    out: List[Dict] = []
    with h5py.File(str(path), "r") as f:
        data = f["data"]
        for name in sorted(data.keys()):
            length = int(data[name]["actions"].shape[0])
            out.append({"name": name, "length": length})
    return out


def read_episode(path: Path, episode_index: int) -> Episode:
    h5py = _import_h5py()
    with h5py.File(str(path), "r") as f:
        data = f["data"]
        names = sorted(data.keys())
        if episode_index >= len(names):
            raise IndexError(f"episode_index {episode_index} ≥ {len(names)} demos in {path}")
        grp = data[names[episode_index]]
        action = np.asarray(grp["actions"][...], dtype=np.float32)
        obs = grp["obs"]

        if "robot0_joint_pos" in obs:
            qpos = np.asarray(obs["robot0_joint_pos"][...], dtype=np.float32)
        else:
            qpos = np.zeros((action.shape[0], 0), dtype=np.float32)

        gripper = None
        if "robot0_gripper_qpos" in obs:
            g = np.asarray(obs["robot0_gripper_qpos"][...], dtype=np.float32)
            gripper = g[:, 0] if g.ndim > 1 else g

        rgbs: Dict[str, np.ndarray] = {}
        depths: Dict[str, np.ndarray] = {}
        for k in obs.keys():
            arr = obs[k]
            if k.endswith("_image") and arr.ndim == 4:
                cam = k[: -len("_image")]
                rgbs[cam] = np.asarray(arr[...], dtype=np.uint8)
            elif k.endswith("_depth") and arr.ndim == 3:
                cam = k[: -len("_depth")]
                depths[cam] = np.asarray(arr[...], dtype=np.float32)

        rewards = np.asarray(grp["rewards"][...], dtype=np.float32) if "rewards" in grp else None
        terminated = np.asarray(grp["dones"][...], dtype=bool) if "dones" in grp else None
        states = np.asarray(grp["states"][...], dtype=np.float32) if "states" in grp else None

        primary = None
        for cam in ("agentview", "robot0_eye_in_hand", "robot0_robotview"):
            if cam in rgbs:
                primary = rgbs.pop(cam)
                break
        if primary is None and rgbs:
            primary = rgbs.pop(sorted(rgbs.keys())[0])

        ep = Episode(
            qpos=qpos,
            action=action,
            rgb=primary,
            rgbs=rgbs,
            depths=depths,
            gripper=gripper,
            rewards=rewards,
            terminated=terminated,
            success=bool(terminated[-1]) if terminated is not None and len(terminated) else None,
            generation_method="ingest:robocasa_hdf5",
            source=str(path),
        )
        if states is not None:
            ep.extras["robosuite_sim_state"] = states
        return ep
