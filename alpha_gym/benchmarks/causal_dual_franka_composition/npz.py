"""Instance-local NPZ archive caching without process-wide monkey patches."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.npyio import NpzFile


class CachedNpzArchive(Mapping[str, np.ndarray]):
    """Cache decompressed arrays for the lifetime of one explicitly closed archive."""

    def __init__(self, path: str | Path, *, allow_pickle: bool = False) -> None:
        archive = np.load(Path(path), allow_pickle=allow_pickle)
        if not isinstance(archive, NpzFile):
            raise TypeError(f"expected an NPZ archive, got {type(archive).__name__}")
        self._archive = archive
        self._cache: dict[str, np.ndarray] = {}
        self._closed = False

    def __getitem__(self, key: str) -> np.ndarray:
        if self._closed:
            raise ValueError("archive is closed")
        if key not in self._cache:
            self._cache[key] = self._archive[key]
        return self._cache[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._archive.files)

    def __len__(self) -> int:
        return len(self._archive.files)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._cache.clear()
        self._archive.close()

    def __enter__(self) -> CachedNpzArchive:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


__all__ = ["CachedNpzArchive"]
