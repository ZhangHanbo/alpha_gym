"""LeRobot-v2-compatible dataset I/O, written and read by this module.

There is NO dependency on the `lerobot` package — alpha_gym owns its I/O.
What we guarantee is the on-disk *layout*, which external LeRobot tooling
can read:

    data/chunk-000/episode_000000.parquet     # per-step rows
    videos/chunk-000/observation.images.<cam>/episode_000000.mp4
    depths/chunk-000/observation.depths.<cam>/episode_000000.npz  # float16
    meta/info.json                            # dataset-level metadata
    meta/episodes.jsonl                       # one row per episode
    meta/tasks.jsonl                          # task_id ↔ language_instruction
    meta/stats.json                           # per-feature mean/std/min/max/count

Parquet via `pyarrow`; mp4 via `imageio` (both optional). When neither is
installed, we degrade gracefully to NPZ-per-episode under
``data/chunk-000/`` so the schema stays usable for tests without those
heavy deps. Depth is stored as float16 compressed NPZ — mp4 is 8-bit and
lossy, which destroys metric depth.

The schema is documented in ``docs/DATA_FORMAT.md``. Required keys per step:
    action, observation.state, timestamp (seconds = frame_index / fps),
    frame_index, episode_index, task_index

Optional keys (varies per task — see ``info.json:features``):
    observation.images.<cam>, observation.depths.<cam>, observation.qvel,
    observation.ee_pose, observation.gripper, language_instruction,
    subtask_id, subtask_done, observation.contact_forces, observation.tactile,
    next.reward, next.success, next.terminated.

Stats are PURE statistics (no epsilon baked in); consumers add `NORM_EPS`
to std at normalization time.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

log = logging.getLogger(__name__)

# Data-format version — independent of the alpha_gym package version.
# 0.7: timestamp is seconds (was frame index); adds next.success, depth
#      sidecars, contact_forces/tactile columns; stats store pure std+count.
CODEBASE_VERSION = "alpha_gym/0.7"
DEFAULT_CHUNK_SIZE = 1000  # episodes per chunk dir; matches LeRobot default

# Epsilon consumers add to a stored std before dividing.
NORM_EPS = 1e-6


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
    depths: Dict[str, np.ndarray] = field(default_factory=dict)  # {cam_name: (T,H,W) float, meters}
    qvel: Optional[np.ndarray] = None     # (T, n_joints)
    ee_pose: Optional[np.ndarray] = None  # (T, 7) xyz+quat
    gripper: Optional[np.ndarray] = None  # (T,)

    # ── Timing ────────────────────────────────────────────────────────
    timestamps: Optional[np.ndarray] = None  # (T,) float32 seconds since reset

    # ── Long-horizon / language ──────────────────────────────────────
    language_instruction: Optional[str] = None       # episode-level
    subtask_id: Optional[np.ndarray] = None          # (T,) int
    subtask_done: Optional[np.ndarray] = None        # (T,) bool

    # ── Contact / tactile (dexterous, force-critical) ────────────────
    contact_forces: Optional[np.ndarray] = None      # (T, n_links, 3) float32
    tactile: Optional[np.ndarray] = None             # (T, *sensor_shape), fixed within an episode

    # ── Outcome ──────────────────────────────────────────────────────
    rewards: Optional[np.ndarray] = None             # (T,)
    successes: Optional[np.ndarray] = None           # (T,) bool — sticky per-step success
    success: Optional[bool] = None                   # episode-level (== successes.any() when both set)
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


def _episode_to_columns(
    ep: Episode, episode_index: int, task_index: int, fps: int
) -> Dict[str, Any]:
    """Flatten an Episode into the LeRobot v2 per-step columnar schema."""
    T = ep.length
    if ep.timestamps is not None:
        timestamps = [float(t) for t in np.asarray(ep.timestamps).reshape(-1)]
    else:
        timestamps = [i / float(fps) for i in range(T)]
    cols: Dict[str, Any] = {
        "action": [ep.action[i].tolist() for i in range(T)],
        "observation.state": [ep.qpos[i].tolist() for i in range(T)],
        "timestamp": timestamps,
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
    if ep.successes is not None:
        cols["next.success"] = [bool(ep.successes[i]) for i in range(T)]
    if ep.terminated is not None:
        cols["next.terminated"] = [bool(ep.terminated[i]) for i in range(T)]
    if ep.contact_forces is not None:
        cols["observation.contact_forces"] = [
            np.asarray(ep.contact_forces[i], dtype=np.float32).reshape(-1).tolist()
            for i in range(T)
        ]
    if ep.tactile is not None:
        cols["observation.tactile"] = [
            np.asarray(ep.tactile[i], dtype=np.float32).reshape(-1).tolist()
            for i in range(T)
        ]
    # Extras pass through
    for k, v in ep.extras.items():
        if isinstance(v, np.ndarray) and v.shape[0] == T:
            cols[f"extra.{k}"] = [v[i].tolist() if v[i].ndim > 0 else v[i].item() for i in range(T)]
    return cols


def _columns_to_episode(
    cols: Dict[str, Any], meta: Dict[str, Any], features: Optional[Dict[str, Any]] = None
) -> Episode:
    """Reverse of `_episode_to_columns`. Image/depth sidecars are loaded and
    merged in by `AlphaGymDataset.load`; ``features`` (from info.json) carries
    the true shapes for flattened columns (contact_forces, tactile)."""
    features = features or {}
    qpos = np.asarray(cols["observation.state"], dtype=np.float32)
    action = np.asarray(cols["action"], dtype=np.float32)
    ep = Episode(qpos=qpos, action=action)
    if "timestamp" in cols:
        ep.timestamps = np.asarray(cols["timestamp"], dtype=np.float32)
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
    if "next.success" in cols:
        ep.successes = np.asarray(cols["next.success"], dtype=bool)
    if "next.terminated" in cols:
        ep.terminated = np.asarray(cols["next.terminated"], dtype=bool)
    for key, attr in (
        ("observation.contact_forces", "contact_forces"),
        ("observation.tactile", "tactile"),
    ):
        if key in cols:
            flat = np.asarray(cols[key], dtype=np.float32)
            shape = (features.get(key) or {}).get("shape")
            if shape:
                flat = flat.reshape((flat.shape[0], *[int(s) for s in shape]))
            setattr(ep, attr, flat)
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


def _depth_path(root: Path, episode_index: int, cam: str,
                chunk_size: int = DEFAULT_CHUNK_SIZE) -> Path:
    chunk = _chunk_for(episode_index, chunk_size)
    return (root / "depths" / f"chunk-{chunk:03d}" / f"observation.depths.{cam}"
            / f"episode_{episode_index:06d}.npz")


def load_stats(root: str | Path) -> Dict[str, Any]:
    """Load ``meta/stats.json`` for a dataset root.

    Stored std is the pure standard deviation — add `NORM_EPS` before
    dividing. Raises FileNotFoundError with a pointer when absent.
    """
    path = Path(root) / "meta" / "stats.json"
    if not path.exists():
        raise FileNotFoundError(
            f"no stats file at {path}; save the dataset with "
            "AlphaGymDataset.save() (stats are written alongside meta/)"
        )
    return json.loads(path.read_text())


# ─────────────────────────────────────────────────────────────────────
# AlphaGymDataset — public façade
# ─────────────────────────────────────────────────────────────────────


@dataclass
class AlphaGymDataset:
    """LeRobot-v2-layout dataset on disk (this module is the only backend).

    Parquet + mp4 when pyarrow/imageio are installed; NPZ fallbacks
    otherwise. Depth streams are float16 NPZ sidecars under ``depths/``.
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

            cols = _episode_to_columns(ep, episode_index=i, task_index=task_index,
                                       fps=self.fps)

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

            # Sidecar depth NPZ (float16: metric data, mp4 would be lossy)
            for cam, frames in ep.depths.items():
                dp = _depth_path(self.root, i, cam, self.chunk_size)
                dp.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dp, frames=np.asarray(frames).astype(np.float16))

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

        version = info.get("codebase_version")
        if version and version != CODEBASE_VERSION:
            log.warning(
                "dataset at %s was written by %s; current format is %s "
                "(timestamp/next.success semantics changed in alpha_gym/0.7)",
                root, version, CODEBASE_VERSION,
            )

        # Episodes metadata
        ep_metas: List[Dict[str, Any]] = []
        ep_jsonl = meta_dir / "episodes.jsonl"
        if ep_jsonl.exists():
            for line in ep_jsonl.read_text().splitlines():
                line = line.strip()
                if line:
                    ep_metas.append(json.loads(line))

        pa = _try_import_pyarrow()
        imageio = _try_import_imageio()
        features = info.get("features", {})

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
            ep = _columns_to_episode(cols, em, features)
            cls._load_sidecars(root, i, ep, chunk_size, imageio)
            episodes.append(ep)
        ds = cls(root=root, episodes=episodes, meta=info,
                 fps=info.get("fps", 30), chunk_size=chunk_size)
        return ds

    # ── Internals ──────────────────────────────────────────────────────

    @classmethod
    def _load_sidecars(cls, root: Path, episode_index: int, ep: Episode,
                       chunk_size: int, imageio) -> None:
        """Read RGB (mp4 or npz fallback) and depth (npz) streams back."""
        chunk = _chunk_for(episode_index, chunk_size)

        # RGB via mp4
        vids_dir = root / "videos" / f"chunk-{chunk:03d}"
        if vids_dir.exists() and imageio is not None:
            for stream_dir in sorted(vids_dir.glob("observation.images.*")):
                cam = stream_dir.name[len("observation.images."):]
                vp = stream_dir / f"episode_{episode_index:06d}.mp4"
                if not vp.exists():
                    continue
                frames = np.stack(imageio.mimread(str(vp), memtest=False))
                if cam == "primary":
                    ep.rgb = frames
                else:
                    ep.rgbs[cam] = frames

        # RGB via npz fallback (written when imageio was unavailable)
        data_dir = _episode_path(root, episode_index, chunk_size).parent
        for np_p in sorted(data_dir.glob(f"episode_{episode_index:06d}.images.*.npz")):
            cam = np_p.name.split(".images.")[1][: -len(".npz")]
            frames = np.load(np_p)["frames"]
            if cam == "primary":
                ep.rgb = frames
            else:
                ep.rgbs[cam] = frames

        # Depth sidecars
        depths_dir = root / "depths" / f"chunk-{chunk:03d}"
        if depths_dir.exists():
            for stream_dir in sorted(depths_dir.glob("observation.depths.*")):
                cam = stream_dir.name[len("observation.depths."):]
                dp = stream_dir / f"episode_{episode_index:06d}.npz"
                if dp.exists():
                    ep.depths[cam] = np.load(dp)["frames"].astype(np.float32)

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
        """LeRobot info.json:features — describes per-step columns and
        sidecar streams. Derived from the first episode (documented; the
        validator cross-checks declared-vs-written for every episode)."""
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
        if ep.subtask_done is not None:
            features["subtask_done"] = {"dtype": "bool", "shape": [1], "names": None}
        if ep.rewards is not None:
            features["next.reward"] = {"dtype": "float32", "shape": [1], "names": None}
        if ep.successes is not None:
            features["next.success"] = {"dtype": "bool", "shape": [1], "names": None}
        if ep.terminated is not None:
            features["next.terminated"] = {"dtype": "bool", "shape": [1], "names": None}
        if ep.contact_forces is not None:
            features["observation.contact_forces"] = {
                "dtype": "float32",
                "shape": [int(s) for s in ep.contact_forces.shape[1:]],
                "names": None,
            }
        if ep.tactile is not None:
            features["observation.tactile"] = {
                "dtype": "float32",
                "shape": [int(s) for s in ep.tactile.shape[1:]],
                "names": None,
            }
        # Cameras
        for cam, frames in _video_streams(ep):
            features[f"observation.images.{cam}"] = {
                "dtype": "video",
                "shape": [int(frames.shape[1]), int(frames.shape[2]), int(frames.shape[3])],
                "names": ["height", "width", "channels"],
                "video_info": {"video.fps": float(self.fps), "has_audio": False},
            }
        for cam, frames in ep.depths.items():
            features[f"observation.depths.{cam}"] = {
                "dtype": "depth",
                "shape": [int(frames.shape[1]), int(frames.shape[2])],
                "names": ["height", "width"],
                "storage": "npz_float16",
            }
        return features

    def _first_instruction_for(self, task_id: str) -> Optional[str]:
        for ep in self.episodes:
            if (ep.task_id or self.meta.get("task_id")) == task_id and ep.language_instruction:
                return ep.language_instruction
        return None

    def _compute_stats(self) -> Dict[str, Any]:
        """Pure per-feature statistics — NO epsilon baked into std;
        consumers add `NORM_EPS` at normalization time."""
        if not self.episodes:
            return {}
        all_qpos = np.concatenate([ep.qpos for ep in self.episodes], axis=0)
        all_action = np.concatenate([ep.action for ep in self.episodes], axis=0)
        def _feature(arr: np.ndarray) -> Dict[str, Any]:
            return {
                "mean": arr.mean(axis=0).tolist(),
                "std": arr.std(axis=0).tolist(),
                "min": arr.min(axis=0).tolist(),
                "max": arr.max(axis=0).tolist(),
                "count": int(arr.shape[0]),
            }
        return {
            "observation.state": _feature(all_qpos),
            "action": _feature(all_action),
        }


def _video_streams(ep: Episode):
    """Yield (cam_name, frames(T,H,W,3)) for every video stream in an Episode."""
    if ep.rgb is not None:
        yield "primary", ep.rgb
    for cam, frames in ep.rgbs.items():
        yield cam, frames


__all__ = [
    "Episode",
    "AlphaGymDataset",
    "CODEBASE_VERSION",
    "NORM_EPS",
    "load_stats",
]
