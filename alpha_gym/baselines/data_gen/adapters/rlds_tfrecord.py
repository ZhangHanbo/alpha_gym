"""RLDS TFRecord → alpha_gym Episode.

Lazy: requires ``tensorflow`` + ``tensorflow_datasets`` (not in default
deps). When called without those installed, raises a clear ImportError.

STATUS: stub — ``read_episode`` is not implemented yet (the TF dependency
is heavy and no in-repo task consumes RLDS data today).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from alpha_gym.baselines.dataset_io import Episode


def _import_tfds():
    try:
        import tensorflow as tf  # type: ignore  # noqa: F401
        import tensorflow_datasets as tfds  # type: ignore
        return tfds
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "RLDS adapter requires `tensorflow` + `tensorflow_datasets`."
        ) from exc


def list_episodes(path: Path) -> List[Dict]:
    tfds = _import_tfds()
    builder = tfds.builder_from_directory(str(path))
    info = builder.info
    n = sum(s.num_examples for s in info.splits.values())
    return [{"name": f"ep_{i:06d}", "length": -1} for i in range(n)]


def read_episode(path: Path, episode_index: int) -> Episode:
    raise NotImplementedError(
        "RLDS read_episode is a stub; full implementation lands with M8 (Octo / RT-X ingest)."
    )
