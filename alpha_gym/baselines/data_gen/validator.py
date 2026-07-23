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
from pathlib import Path
from typing import Iterable, List

import numpy as np

from alpha_gym.baselines.dataset_io import Episode, AlphaGymDataset


class ValidationError(ValueError):
    """Raised when an episode or dataset fails validation."""


_REQUIRED_SHAPES = {
    # name → (must be 1D? min_dim_count, dtype-kind set)
    "qpos": (False, 2, {"f"}),       # (T, n)
    "action": (False, 2, {"f"}),     # (T, action_dim)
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

    # Length agreement
    T = ep.qpos.shape[0]
    if ep.action.shape[0] != T:
        raise ValidationError(f"length mismatch: qpos T={T} vs action T={ep.action.shape[0]}")
    if T == 0:
        raise ValidationError("episode has zero steps")

    # Optional arrays must align in T if present
    for opt_name in ("qvel", "ee_pose", "gripper", "rewards", "terminated",
                     "subtask_id", "subtask_done"):
        v = getattr(ep, opt_name)
        if v is not None and getattr(v, "shape", (T,))[0] != T:
            raise ValidationError(f"optional {opt_name!r} length {v.shape[0]} != qpos length {T}")

    # Image streams must align in T
    if ep.rgb is not None and ep.rgb.shape[0] != T:
        raise ValidationError(f"rgb length {ep.rgb.shape[0]} != qpos length {T}")
    for cam, frames in ep.rgbs.items():
        if frames.shape[0] != T:
            raise ValidationError(f"rgbs[{cam}] length {frames.shape[0]} != qpos length {T}")

    # Success requirement
    if require_success and ep.success is False:
        raise ValidationError("episode marked unsuccessful (require_success=True)")


def validate(root: str | Path) -> "ValidationReport":
    """Round-trip a dataset and return a report. Raises if unrecoverable."""
    root = Path(root)
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        raise ValidationError(f"missing meta/info.json under {root}")
    info = json.loads(info_path.read_text())

    ds = AlphaGymDataset.load(root)
    if not ds.episodes:
        raise ValidationError(f"loaded zero episodes from {root}")

    errors: List[str] = []
    for i, ep in enumerate(ds.episodes):
        try:
            validate_episode(ep, require_success=False)
        except ValidationError as exc:
            errors.append(f"ep{i}: {exc}")

    declared_n = info.get("total_episodes", -1)
    if declared_n != len(ds.episodes):
        errors.append(f"info.total_episodes={declared_n} but loaded {len(ds.episodes)}")

    report = ValidationReport(
        root=root,
        n_episodes=len(ds.episodes),
        total_frames=sum(ep.length for ep in ds.episodes),
        errors=tuple(errors),
        info=info,
    )
    return report


class ValidationReport:
    def __init__(self, *, root: Path, n_episodes: int, total_frames: int,
                 errors: Iterable[str], info: dict) -> None:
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
        return (f"<ValidationReport {status} root={self.root} "
                f"episodes={self.n_episodes} frames={self.total_frames}>")


__all__ = ["ValidationError", "ValidationReport", "validate", "validate_episode"]
