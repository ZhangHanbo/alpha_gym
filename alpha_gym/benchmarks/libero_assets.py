"""Shared integrity checks for the two isolated LIBERO runtimes."""

from __future__ import annotations

import subprocess
from hashlib import sha256
from pathlib import Path
from typing import Any


def check_checkout(source: Path, package: str, revision: str) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(source), *args], text=True, timeout=10).strip()

    try:
        if (
            Path(git("rev-parse", "--show-toplevel")).resolve() != source
            or git("rev-parse", "HEAD") != revision
            or git("status", "--porcelain", "--", package)
        ):
            raise ValueError(f"Expected a clean {package} checkout at {revision} in {source}")
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"Cannot verify pinned {package} checkout at {source}") from error


def check_files(catalog: str, task: str, bddl: Path, states: Path | None) -> dict[str, Any]:
    from alpha_gym.catalog import task_entry

    row = task_entry(catalog, task)
    for path, key in ((bddl, "bddl_sha256"), (states, "states_sha256")):
        if path is not None and (not path.is_file() or sha256(path.read_bytes()).hexdigest() != row[key]):
            raise ValueError(f"{catalog} {task} does not match the published {key} at {path}")
    return row
