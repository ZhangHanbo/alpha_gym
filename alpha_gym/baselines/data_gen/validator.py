"""Episode + dataset validation.

Two entry points:

- ``validate_episode(ep, require_success=False)`` — syntactic + semantic checks
  on a single Episode in memory. Used by the Recorder before commit.
- ``validate(root)`` — round-trip check on a persisted dataset (load + per-ep
  validate + schema sanity). Used by ``tools/data_gen/validate.py`` in CI.

A failure raises `ValidationError` with a human-readable reason. The Recorder
catches and routes to ``_rejected/``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from alpha_gym.baselines.dataset_io import AlphaGymDataset, Episode


class ValidationError(ValueError):
    """Raised when an episode or dataset fails validation."""


_REQUIRED_SHAPES = {
    # name → (must be 1D? min_dim_count, dtype-kind set)
    "qpos": (False, 2, {"f"}),  # (T, n)
    "action": (False, 2, {"f"}),  # (T, action_dim)
}


def validate_episode(ep: Episode, *, require_success: bool = False) -> None:
    """Raise `ValidationError` if `ep` is malformed."""
    # Required arrays
    for name, (_must_1d, min_dim, kinds) in _REQUIRED_SHAPES.items():
        arr = getattr(ep, name)
        if arr is None:
            raise ValidationError(f"missing required array {name!r}")
        if not isinstance(arr, np.ndarray):
            raise ValidationError(f"{name!r} not ndarray (got {type(arr).__name__})")
        if arr.ndim < min_dim:
            raise ValidationError(f"{name!r} has ndim={arr.ndim}, expected ≥{min_dim}")
        if arr.dtype.kind not in kinds:
            raise ValidationError(f"{name!r} dtype.kind={arr.dtype.kind!r}, expected one of {kinds}")
        if not np.isfinite(arr).all():
            raise ValidationError(f"{name!r} contains non-finite values (NaN/Inf)")

    # Width: a (T, 0) qpos/action means the adapter failed to extract data —
    # structurally "valid" but useless downstream. Reject loudly.
    if ep.qpos.shape[1] == 0:
        raise ValidationError("qpos has zero joint dims (T, 0) — adapter failed to extract proprioception")
    if ep.action.shape[1] == 0:
        raise ValidationError("action has zero dims (T, 0)")

    # Length agreement
    T = ep.qpos.shape[0]
    if ep.action.shape[0] != T:
        raise ValidationError(f"length mismatch: qpos T={T} vs action T={ep.action.shape[0]}")
    if T == 0:
        raise ValidationError("episode has zero steps")

    # Optional arrays must align in T if present
    for opt_name in (
        "qvel",
        "ee_pose",
        "gripper",
        "rewards",
        "terminated",
        "subtask_id",
        "subtask_done",
        "successes",
        "timestamps",
        "contact_forces",
        "tactile",
    ):
        v = getattr(ep, opt_name)
        if v is not None and getattr(v, "shape", (T,))[0] != T:
            raise ValidationError(f"optional {opt_name!r} length {v.shape[0]} != qpos length {T}")

    # Timestamps: seconds since reset — start at 0, strictly increasing
    if ep.timestamps is not None:
        ts = np.asarray(ep.timestamps, dtype=np.float64).reshape(-1)
        if abs(float(ts[0])) > 1e-6:
            raise ValidationError(f"timestamps must start at 0.0 (got {ts[0]!r})")
        if T > 1 and not (np.diff(ts) > 0).all():
            raise ValidationError("timestamps must be strictly increasing")

    # Image / depth streams must align in T
    if ep.rgb is not None and ep.rgb.shape[0] != T:
        raise ValidationError(f"rgb length {ep.rgb.shape[0]} != qpos length {T}")
    for cam, frames in ep.rgbs.items():
        if frames.shape[0] != T:
            raise ValidationError(f"rgbs[{cam}] length {frames.shape[0]} != qpos length {T}")
    for cam, frames in ep.depths.items():
        if frames.shape[0] != T:
            raise ValidationError(f"depths[{cam}] length {frames.shape[0]} != qpos length {T}")

    # Success requirement
    if require_success and ep.success is False:
        raise ValidationError("episode marked unsuccessful (require_success=True)")


def validate(root: str | Path) -> ValidationReport:
    """Round-trip a dataset and return a report. Raises if unrecoverable."""
    root = Path(root)
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        raise ValidationError(f"missing meta/info.json under {root}")
    info = json.loads(info_path.read_text())

    ds = AlphaGymDataset.load(root)
    if not ds.episodes:
        raise ValidationError(f"loaded zero episodes from {root}")

    errors: list[str] = []
    for i, ep in enumerate(ds.episodes):
        try:
            validate_episode(ep, require_success=False)
        except ValidationError as exc:
            errors.append(f"ep{i}: {exc}")

    declared_n = info.get("total_episodes", -1)
    if declared_n != len(ds.episodes):
        errors.append(f"info.total_episodes={declared_n} but loaded {len(ds.episodes)}")

    # Timestamp spacing must match the declared fps (5% tolerance).
    fps = float(info.get("fps", 30))
    for i, ep in enumerate(ds.episodes):
        if ep.timestamps is not None and ep.length > 1:
            spacing = np.diff(np.asarray(ep.timestamps, dtype=np.float64))
            expected = 1.0 / fps
            if not np.allclose(spacing, expected, rtol=0.05):
                errors.append(
                    f"ep{i}: timestamp spacing {spacing.mean():.5f}s deviates from 1/fps={expected:.5f}s"
                )

    errors.extend(_cross_check_features(root, info, ds))

    report = ValidationReport(
        root=root,
        n_episodes=len(ds.episodes),
        total_frames=sum(ep.length for ep in ds.episodes),
        errors=tuple(errors),
        info=info,
    )
    return report


def _cross_check_features(root: Path, info: dict, ds: AlphaGymDataset) -> list[str]:
    """Declared-vs-written cross-check, both directions, on episode 0.

    Every key in info["features"] must exist on disk (a parquet/npz column,
    an mp4/npz video stream, or a depth npz), and every non-extra column
    written for episode 0 must be declared.
    """
    errors: list[str] = []
    features: dict = info.get("features", {}) or {}
    if not ds.episodes:
        return errors

    chunk_size = info.get("chunks_size", 1000)
    from alpha_gym.baselines.dataset_io import (
        AlphaGymDataset as _DS,
    )
    from alpha_gym.baselines.dataset_io import (
        _depth_path,
        _episode_path,
        _try_import_pyarrow,
        _video_path,
    )

    parquet_p = _episode_path(root, 0, chunk_size, ext="parquet")
    npz_p = _episode_path(root, 0, chunk_size, ext="npz")
    pa = _try_import_pyarrow()
    if parquet_p.exists() and pa is not None:
        cols = set(_DS._read_parquet(parquet_p, pa))
    elif npz_p.exists():
        cols = set(_DS._read_npz(npz_p))
    else:
        return [f"episode 0 payload missing under {root}/data"]

    for key in features:
        if key.startswith("observation.images."):
            cam = key[len("observation.images.") :]
            vp = _video_path(root, 0, cam, chunk_size)
            fallback = npz_p.with_name(npz_p.stem + f".images.{cam}.npz")
            fallback2 = parquet_p.with_name(parquet_p.stem + f".images.{cam}.npz")
            if not (vp.exists() or fallback.exists() or fallback2.exists()):
                errors.append(f"declared feature {key!r} has no video/npz on disk")
        elif key.startswith("observation.depths."):
            cam = key[len("observation.depths.") :]
            if not _depth_path(root, 0, cam, chunk_size).exists():
                errors.append(f"declared feature {key!r} has no depth npz on disk")
        elif key not in cols:
            errors.append(f"declared feature {key!r} missing from episode 0 columns")

    for col in cols:
        if col.startswith("extra."):
            continue
        if col not in features:
            errors.append(f"column {col!r} written but not declared in features")
    return errors


class ValidationReport:
    def __init__(
        self, *, root: Path, n_episodes: int, total_frames: int, errors: Iterable[str], info: dict
    ) -> None:
        self.root = root
        self.n_episodes = n_episodes
        self.total_frames = total_frames
        self.errors = tuple(errors)
        self.info = info

    @property
    def ok(self) -> bool:
        return not self.errors

    def __repr__(self) -> str:
        status = "OK" if self.ok else f"{len(self.errors)} ERROR(S)"
        return (
            f"<ValidationReport {status} root={self.root} "
            f"episodes={self.n_episodes} frames={self.total_frames}>"
        )


__all__ = ["ValidationError", "ValidationReport", "validate", "validate_episode"]
