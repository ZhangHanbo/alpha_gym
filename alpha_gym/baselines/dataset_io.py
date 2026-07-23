"""LeRobot v2-compatible dataset I/O.

Wraps `lerobot.LeRobotDataset` when installed. Falls back to a thin
in-process backend that mirrors the LeRobot v2 directory layout:

    data/chunk-000/episode_000000.parquet     # per-step rows
    videos/chunk-000/observation.images.<cam>/episode_000000.mp4
    meta/info.json                            # dataset-level metadata
    meta/episodes.jsonl                       # one row per episode
    meta/tasks.jsonl                          # task_id ↔ language_instruction
    meta/stats.json                           # per-feature mean/std/min/max

Parquet via `pyarrow`; mp4 via `imageio` (both optional). When neither is
installed, we degrade gracefully to NPZ-per-episode under
``data/chunk-000/`` so the schema stays usable for tests without those
heavy deps.

The schema is documented in ``docs/DATA_FORMAT.md``. Required keys per step:
    action, observation.state, timestamp, frame_index, episode_index, task_index

Optional keys (varies per task — see ``info.json:features``):
    observation.images.<cam>, observation.depths.<cam>, observation.qvel,
    observation.ee_pose, observation.gripper, language_instruction,
    subtask_id, subtask_done, observation.contact_forces, observation.tactile,
    next.reward, next.success, next.terminated.

Keeps demonstrations vendor-agnostic so downstream training (BC, diffusion,
ACT, VLA) can switch dataset backends without code change.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

CODEBASE_VERSION = "alpha_gym/0.6"
DEFAULT_CHUNK_SIZE = 1000  # episodes per chunk dir; matches LeRobot default


@dataclass
class Episode:
    """One demonstration trajectory.

    Required arrays use shape (T, ...) where T is the number of steps.
    Optional arrays may be None or absent. Vendor-specific extras go in
    ``extras``; they are written to parquet as additional columns.
    """

    # ── Required ──────────────────────────────────────────────────────
    qpos: np.ndarray              # (T, n_joints) float32 — observation.state
    action: np.ndarray            # (T, action_dim) float32

    # ── Common observation ────────────────────────────────────────────
    rgb: Optional[np.ndarray] = None      # (T, H, W, 3) uint8 — primary camera
    rgbs: Dict[str, np.ndarray] = field(default_factory=dict)  # multi-cam {cam_name: (T,H,W,3)}
    depths: Dict[str, np.ndarray] = field(default_factory=dict)  # {cam_name: (T,H,W)}
    qvel: Optional[np.ndarray] = None     # (T, n_joints)
    ee_pose: Optional[np.ndarray] = None  # (T, 7) xyz+quat
    gripper: Optional[np.ndarray] = None  # (T,)

    # ── Long-horizon / language ──────────────────────────────────────
    language_instruction: Optional[str] = None       # episode-level
    subtask_id: Optional[np.ndarray] = None          # (T,) int
    subtask_done: Optional[np.ndarray] = None        # (T,) bool

    # ── Contact / tactile (dexterous, force-critical) ────────────────
    contact_forces: Optional[np.ndarray] = None      # (T, n_links, 3)
    tactile: Optional[np.ndarray] = None             # variable shape

    # ── Outcome ──────────────────────────────────────────────────────
    rewards: Optional[np.ndarray] = None             # (T,)
    success: Optional[bool] = None
    terminated: Optional[np.ndarray] = None          # (T,)

    # ── Per-episode metadata ─────────────────────────────────────────
    task_id: Optional[str] = None
    embodiment: Optional[str] = None
    sim_backend: Optional[str] = None
    sim_version: Optional[str] = None
    seed: Optional[int] = None
    asset_bundle_sha: Optional[str] = None
    generation_method: Optional[str] = None
    source: Optional[str] = None
    subtask_labels: Sequence[str] = ()

    # ── Free-form ────────────────────────────────────────────────────
    extras: Dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return int(self.qpos.shape[0])


# ─────────────────────────────────────────────────────────────────────
# Backend plumbing
# ─────────────────────────────────────────────────────────────────────


def _try_import_lerobot():
    try:
        import lerobot  # type: ignore
        return lerobot
    except ImportError:
        return None


def _try_import_pyarrow():
    try:
        import pyarrow  # type: ignore
        return pyarrow
    except ImportError:
        return None


def _try_import_imageio():
    try:
        import imageio  # type: ignore
        return imageio
    except ImportError:
        return None


def _episode_to_columns(ep: Episode, episode_index: int, task_index: int) -> Dict[str, Any]:
    """Flatten an Episode into the LeRobot v2 per-step columnar schema."""
    T = ep.length
    cols: Dict[str, Any] = {
        "action": [ep.action[i].tolist() for i in range(T)],
        "observation.state": [ep.qpos[i].tolist() for i in range(T)],
        "timestamp": [float(i) for i in range(T)],   # placeholder; overwritten if extras has it
        "frame_index": list(range(T)),
        "episode_index": [episode_index] * T,
        "task_index": [task_index] * T,
    }
    if ep.qvel is not None:
        cols["observation.qvel"] = [ep.qvel[i].tolist() for i in range(T)]
    if ep.ee_pose is not None:
        cols["observation.ee_pose"] = [ep.ee_pose[i].tolist() for i in range(T)]
    if ep.gripper is not None:
        cols["observation.gripper"] = [float(ep.gripper[i]) for i in range(T)]
    if ep.subtask_id is not None:
        cols["subtask_id"] = [int(ep.subtask_id[i]) for i in range(T)]
    if ep.subtask_done is not None:
        cols["subtask_done"] = [bool(ep.subtask_done[i]) for i in range(T)]
    if ep.rewards is not None:
        cols["next.reward"] = [float(ep.rewards[i]) for i in range(T)]
    if ep.terminated is not None:
        cols["next.terminated"] = [bool(ep.terminated[i]) for i in range(T)]
    # Extras pass through
    for k, v in ep.extras.items():
        if isinstance(v, np.ndarray) and v.shape[0] == T:
            cols[f"extra.{k}"] = [v[i].tolist() if v[i].ndim > 0 else v[i].item() for i in range(T)]
    return cols


def _columns_to_episode(cols: Dict[str, Any], meta: Dict[str, Any]) -> Episode:
    """Reverse of `_episode_to_columns`. Image/depth columns are loaded
    separately by the parent dataset (via mp4 sidecars) and merged in."""
    qpos = np.asarray(cols["observation.state"], dtype=np.float32)
    action = np.asarray(cols["action"], dtype=np.float32)
    ep = Episode(qpos=qpos, action=action)
    if "observation.qvel" in cols:
        ep.qvel = np.asarray(cols["observation.qvel"], dtype=np.float32)
    if "observation.ee_pose" in cols:
        ep.ee_pose = np.asarray(cols["observation.ee_pose"], dtype=np.float32)
    if "observation.gripper" in cols:
        ep.gripper = np.asarray(cols["observation.gripper"], dtype=np.float32)
    if "subtask_id" in cols:
        ep.subtask_id = np.asarray(cols["subtask_id"], dtype=np.int32)
    if "subtask_done" in cols:
        ep.subtask_done = np.asarray(cols["subtask_done"], dtype=bool)
    if "next.reward" in cols:
        ep.rewards = np.asarray(cols["next.reward"], dtype=np.float32)
    if "next.terminated" in cols:
        ep.terminated = np.asarray(cols["next.terminated"], dtype=bool)
    for k, v in cols.items():
        if k.startswith("extra."):
            ep.extras[k[len("extra."):]] = np.asarray(v)
    ep.language_instruction = meta.get("language_instruction")
    ep.task_id = meta.get("task_id")
    ep.embodiment = meta.get("embodiment")
    ep.sim_backend = meta.get("sim_backend")
    ep.sim_version = meta.get("sim_version")
    ep.seed = meta.get("seed")
    ep.asset_bundle_sha = meta.get("asset_bundle_sha")
    ep.generation_method = meta.get("generation_method")
    ep.source = meta.get("source")
    ep.subtask_labels = tuple(meta.get("subtask_labels", ()))
    ep.success = meta.get("success")
    return ep


def _chunk_for(episode_index: int, chunk_size: int = DEFAULT_CHUNK_SIZE) -> int:
    return episode_index // chunk_size


def _episode_path(root: Path, episode_index: int, chunk_size: int = DEFAULT_CHUNK_SIZE,
                  ext: str = "parquet") -> Path:
    chunk = _chunk_for(episode_index, chunk_size)
    return root / "data" / f"chunk-{chunk:03d}" / f"episode_{episode_index:06d}.{ext}"


def _video_path(root: Path, episode_index: int, cam: str,
                chunk_size: int = DEFAULT_CHUNK_SIZE) -> Path:
    chunk = _chunk_for(episode_index, chunk_size)
    return (root / "videos" / f"chunk-{chunk:03d}" / f"observation.images.{cam}"
            / f"episode_{episode_index:06d}.mp4")


# ─────────────────────────────────────────────────────────────────────
# AlphaGymDataset — public façade
# ─────────────────────────────────────────────────────────────────────


@dataclass
class AlphaGymDataset:
    """LeRobot v2 dataset on disk.

    Two backends:
    1. If `lerobot` package is importable, we delegate I/O to LeRobotDataset.
       (Hooked in by `_save_via_lerobot` / `_load_via_lerobot` — TODO.)
    2. Otherwise we use the in-process pyarrow / NPZ fallback.
    """

    root: Path
    episodes: List[Episode] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)
    fps: int = 30
    chunk_size: int = DEFAULT_CHUNK_SIZE

    def __post_init__(self) -> None:
        self.root = Path(self.root)

    # ── Authoring ──────────────────────────────────────────────────────

    def add(self, ep: Episode) -> int:
        idx = len(self.episodes)
        self.episodes.append(ep)
        return idx

    # ── Persistence ────────────────────────────────────────────────────

    def save(self) -> None:
        """Write to disk in LeRobot v2 layout."""
        self.root.mkdir(parents=True, exist_ok=True)
        meta_dir = self.root / "meta"
        meta_dir.mkdir(exist_ok=True)

        pa = _try_import_pyarrow()
        imageio = _try_import_imageio()

        episodes_jsonl_lines: List[str] = []
        tasks_seen: Dict[str, int] = {}
        total_frames = 0

        for i, ep in enumerate(self.episodes):
            task_id = ep.task_id or self.meta.get("task_id", "unknown")
            if task_id not in tasks_seen:
                tasks_seen[task_id] = len(tasks_seen)
            task_index = tasks_seen[task_id]

            cols = _episode_to_columns(ep, episode_index=i, task_index=task_index)

            ep_path = _episode_path(self.root, i, self.chunk_size,
                                    ext="parquet" if pa is not None else "npz")
            ep_path.parent.mkdir(parents=True, exist_ok=True)

            if pa is not None:
                self._write_parquet(ep_path, cols, pa)
            else:
                self._write_npz(ep_path, cols)

            # Sidecar mp4(s) for video streams
            for cam, frames in _video_streams(ep):
                if imageio is not None:
                    vp = _video_path(self.root, i, cam, self.chunk_size)
                    vp.parent.mkdir(parents=True, exist_ok=True)
                    self._write_mp4(vp, frames, fps=self.fps, imageio=imageio)
                else:
                    # Fallback: persist as npz alongside parquet
                    ap_path = ep_path.with_name(ep_path.stem + f".images.{cam}.npz")
                    np.savez_compressed(ap_path, frames=frames)

            ep_meta = {
                "episode_index": i,
                "length": ep.length,
                "task_id": task_id,
                "language_instruction": ep.language_instruction,
                "embodiment": ep.embodiment,
                "sim_backend": ep.sim_backend,
                "sim_version": ep.sim_version,
                "seed": ep.seed,
                "asset_bundle_sha": ep.asset_bundle_sha,
                "success": ep.success,
                "generation_method": ep.generation_method,
                "source": ep.source,
                "subtask_labels": list(ep.subtask_labels),
            }
            episodes_jsonl_lines.append(json.dumps(ep_meta, sort_keys=True))
            total_frames += ep.length

        # ── meta files ────────────────────────────────────────────────
        info = {
            "codebase_version": CODEBASE_VERSION,
            "fps": self.fps,
            "chunks_size": self.chunk_size,
            "total_episodes": len(self.episodes),
            "total_frames": total_frames,
            "robot_type": self.meta.get("robot_type", "unknown"),
            "features": self._describe_features(),
            **{k: v for k, v in self.meta.items() if k not in ("robot_type",)},
        }
        (meta_dir / "info.json").write_text(json.dumps(info, indent=2, sort_keys=True))
        (meta_dir / "episodes.jsonl").write_text("\n".join(episodes_jsonl_lines) + ("\n" if episodes_jsonl_lines else ""))
        tasks_jsonl = "\n".join(
            json.dumps({"task_index": idx, "task_id": tid,
                        "language_instruction": self._first_instruction_for(tid)},
                       sort_keys=True)
            for tid, idx in sorted(tasks_seen.items(), key=lambda kv: kv[1])
        )
        (meta_dir / "tasks.jsonl").write_text(tasks_jsonl + ("\n" if tasks_jsonl else ""))
        (meta_dir / "stats.json").write_text(json.dumps(self._compute_stats(), indent=2))

    @classmethod
    def load(cls, root: str | Path) -> "AlphaGymDataset":
        root = Path(root)
        meta_dir = root / "meta"

        info: Dict[str, Any] = {}
        if (meta_dir / "info.json").exists():
            info = json.loads((meta_dir / "info.json").read_text())

        # Episodes metadata
        ep_metas: List[Dict[str, Any]] = []
        ep_jsonl = meta_dir / "episodes.jsonl"
        if ep_jsonl.exists():
            for line in ep_jsonl.read_text().splitlines():
                line = line.strip()
                if line:
                    ep_metas.append(json.loads(line))

        pa = _try_import_pyarrow()

        episodes: List[Episode] = []
        chunk_size = info.get("chunks_size", DEFAULT_CHUNK_SIZE)
        for em in ep_metas:
            i = em["episode_index"]
            parquet_p = _episode_path(root, i, chunk_size, ext="parquet")
            npz_p = _episode_path(root, i, chunk_size, ext="npz")
            if parquet_p.exists() and pa is not None:
                cols = cls._read_parquet(parquet_p, pa)
            elif npz_p.exists():
                cols = cls._read_npz(npz_p)
            else:
                # Stale episodes.jsonl row; skip.
                continue
            ep = _columns_to_episode(cols, em)
            episodes.append(ep)
        ds = cls(root=root, episodes=episodes, meta=info,
                 fps=info.get("fps", 30), chunk_size=chunk_size)
        return ds

    # ── Internals ──────────────────────────────────────────────────────

    @staticmethod
    def _write_parquet(path: Path, cols: Dict[str, Any], pa) -> None:
        import pyarrow.parquet as pq  # type: ignore
        table = pa.table(cols)
        pq.write_table(table, str(path), compression="zstd")

    @staticmethod
    def _read_parquet(path: Path, pa) -> Dict[str, Any]:
        import pyarrow.parquet as pq  # type: ignore
        table = pq.read_table(str(path))
        return {name: table.column(name).to_pylist() for name in table.column_names}

    @staticmethod
    def _write_npz(path: Path, cols: Dict[str, Any]) -> None:
        np.savez_compressed(path, **{k: np.asarray(v, dtype=object) if isinstance(v[0], list) else np.asarray(v)
                                     for k, v in cols.items()})

    @staticmethod
    def _read_npz(path: Path) -> Dict[str, Any]:
        data = dict(np.load(path, allow_pickle=True))
        out: Dict[str, Any] = {}
        for k, v in data.items():
            arr = v
            if arr.dtype == object:
                out[k] = [a.tolist() if hasattr(a, "tolist") else a for a in arr]
            else:
                out[k] = arr.tolist()
        return out

    @staticmethod
    def _write_mp4(path: Path, frames: np.ndarray, *, fps: int, imageio) -> None:
        # frames: (T, H, W, 3) uint8
        with imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8) as w:
            for frame in frames:
                w.append_data(frame)

    def _describe_features(self) -> Dict[str, Any]:
        """LeRobot info.json:features — describes per-step columns."""
        if not self.episodes:
            return {}
        ep = self.episodes[0]
        features: Dict[str, Any] = {
            "action": {"dtype": "float32", "shape": [int(ep.action.shape[1])], "names": None},
            "observation.state": {"dtype": "float32", "shape": [int(ep.qpos.shape[1])], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        }
        if ep.qvel is not None:
            features["observation.qvel"] = {"dtype": "float32", "shape": [int(ep.qvel.shape[1])], "names": None}
        if ep.ee_pose is not None:
            features["observation.ee_pose"] = {"dtype": "float32", "shape": [int(ep.ee_pose.shape[1])], "names": None}
        if ep.gripper is not None:
            features["observation.gripper"] = {"dtype": "float32", "shape": [1], "names": None}
        if ep.subtask_id is not None:
            features["subtask_id"] = {"dtype": "int32", "shape": [1], "names": None}
        if ep.rewards is not None:
            features["next.reward"] = {"dtype": "float32", "shape": [1], "names": None}
        # Cameras
        for cam, frames in _video_streams(ep):
            features[f"observation.images.{cam}"] = {
                "dtype": "video",
                "shape": [int(frames.shape[1]), int(frames.shape[2]), int(frames.shape[3])],
                "names": ["height", "width", "channels"],
                "video_info": {"video.fps": float(self.fps), "has_audio": False},
            }
        return features

    def _first_instruction_for(self, task_id: str) -> Optional[str]:
        for ep in self.episodes:
            if (ep.task_id or self.meta.get("task_id")) == task_id and ep.language_instruction:
                return ep.language_instruction
        return None

    def _compute_stats(self) -> Dict[str, Any]:
        if not self.episodes:
            return {}
        all_qpos = np.concatenate([ep.qpos for ep in self.episodes], axis=0)
        all_action = np.concatenate([ep.action for ep in self.episodes], axis=0)
        return {
            "observation.state": {
                "mean": all_qpos.mean(axis=0).tolist(),
                "std": (all_qpos.std(axis=0) + 1e-8).tolist(),
                "min": all_qpos.min(axis=0).tolist(),
                "max": all_qpos.max(axis=0).tolist(),
            },
            "action": {
                "mean": all_action.mean(axis=0).tolist(),
                "std": (all_action.std(axis=0) + 1e-8).tolist(),
                "min": all_action.min(axis=0).tolist(),
                "max": all_action.max(axis=0).tolist(),
            },
        }


def _video_streams(ep: Episode):
    """Yield (cam_name, frames(T,H,W,3)) for every video stream in an Episode."""
    if ep.rgb is not None:
        yield "primary", ep.rgb
    for cam, frames in ep.rgbs.items():
        yield cam, frames


__all__ = ["Episode", "AlphaGymDataset", "CODEBASE_VERSION"]
