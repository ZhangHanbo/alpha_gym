"""Captures episodes from a Generator → adds sim_version, asset_sha → writes LeRobot v2.

The Recorder is the glue between a `Generator` (which knows how to produce an
Episode) and a `AlphaGymDataset` (which knows how to write LeRobot v2 on disk).
It is responsible for:

1. tagging provenance (sim_version, asset_bundle_sha, embodiment URDF sha)
2. routing through the validator before commit
3. moving rejected episodes to ``<root>/_rejected/``
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from alpha_gym.baselines.data_gen.generators import Generator
from alpha_gym.baselines.data_gen.validator import ValidationError, validate_episode
from alpha_gym.baselines.dataset_io import AlphaGymDataset, Episode

log = logging.getLogger(__name__)


@dataclass
class Recorder:
    """Run a Generator N times, validate, write LeRobot v2 dataset."""

    out_root: Path
    generator: Generator
    fps: int = 30

    def __post_init__(self) -> None:
        self.out_root = Path(self.out_root)

    def record(
        self,
        *,
        n_episodes: int,
        seeds: Iterable[int] | None = None,
        language_instruction: str | None = None,
        accept_failed: bool = False,
    ) -> AlphaGymDataset:
        """Generate N episodes and persist as a LeRobot v2 dataset.

        Success semantics: ``Episode.success`` is True when the task's
        success predicate fired at ANY step (``success_registry.
        evaluate_step`` — the same decision the eval runner uses), False
        when it never fired, and None when unlabeled (e.g. ingest sources
        without outcomes). ``require_success`` (the default) rejects only
        explicit False — truncated-but-successful demos are kept, unlabeled
        ingest passes through.

        accept_failed=True also keeps predicate-negative episodes (useful
        for negative examples and curriculum).
        """
        seeds_iter = list(seeds) if seeds is not None else list(range(n_episodes))
        if len(seeds_iter) < n_episodes:
            seeds_iter = (seeds_iter + list(range(len(seeds_iter), n_episodes)))[:n_episodes]

        ds = AlphaGymDataset(root=self.out_root, fps=self.fps)
        accepted: list[Episode] = []
        rejected_root = self.out_root / "_rejected"

        sim_version = _detect_sim_version()
        asset_sha = _asset_bundle_sha()

        for i, seed in enumerate(seeds_iter[:n_episodes]):
            try:
                ep = self.generator.generate(seed=int(seed), language_instruction=language_instruction)
            except Exception as exc:  # noqa: BLE001 — generator failure is a per-episode reject
                log.warning("generator raised on seed=%d: %s", seed, exc)
                _save_reject_log(rejected_root, i, f"{type(exc).__name__}: {exc}")
                continue

            ep.sim_version = ep.sim_version or sim_version
            ep.asset_bundle_sha = ep.asset_bundle_sha or asset_sha

            try:
                validate_episode(ep, require_success=not accept_failed)
            except ValidationError as exc:
                log.warning("ep %d rejected: %s", i, exc)
                _save_reject_log(rejected_root, i, str(exc))
                continue

            accepted.append(ep)
            ds.add(ep)

        ds.meta.update(
            {
                "task_id": self.generator.spec.task_id if hasattr(self.generator, "spec") else None,
                "robot_type": (
                    self.generator.spec.embodiment_name if hasattr(self.generator, "spec") else "unknown"
                ),
                "n_attempted": n_episodes,
                "n_accepted": len(accepted),
                "n_rejected": n_episodes - len(accepted),
                "language_instruction": language_instruction,
            }
        )
        ds.save()
        log.info("recorded %d/%d episodes to %s", len(accepted), n_episodes, self.out_root)
        return ds


def _detect_sim_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return f"pybullet=={version('pybullet')}"
    except PackageNotFoundError:
        return "not-installed"


def _asset_bundle_sha() -> str:
    """Hash the registered asset URIs so determinism tests can detect drift."""
    try:
        from alpha_gym.assets import all_records

        h = hashlib.sha256()
        for rec in all_records().values():
            h.update(rec.name.encode())
            h.update((rec.sha256 or "").encode())
        return h.hexdigest()[:16]
    except Exception:  # noqa: BLE001
        return "unknown"


def _save_reject_log(root: Path, idx: int, reason: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / f"reject_{idx:06d}.txt").write_text(reason)
