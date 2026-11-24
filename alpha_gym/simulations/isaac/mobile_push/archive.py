"""Read-only helpers for verifying immutable MobilePush archive inputs."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .config import PathConfig


def validate_identifier(value: str, label: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError(f"Invalid {label}: expected an asset identifier, not a path")
    return value


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contained(root: Path, reference: str, *, base: Path | None = None) -> Path:
    if not isinstance(reference, str) or Path(reference).is_absolute():
        raise ValueError("Archive references must be relative paths")
    target = ((base or root) / reference).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"Reference escapes the archive: {reference}")
    return target


def resolve_robot_asset(paths: PathConfig, reference: dict) -> Path:
    key = reference.get("path_key")
    if key != "autolife_sim_root":
        raise ValueError("Unexpected external robot asset root")
    asset = contained(paths.paths[key], reference["relative_path"])
    if not asset.is_file() or sha256(asset) != reference["sha256"]:
        raise ValueError("Original robot asset is missing or differs from the frozen hash")
    return asset


def verify_archive(root: Path) -> None:
    """Verify every checksummed artifact in a complete runtime archive."""
    checksums = read_json(root / "checksums.json")["files"]
    for name, digest in checksums.items():
        path = contained(root, name)
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Archived file missing or changed: {name}")
    for section in ("templates", "tasks"):
        for path in (root / section).rglob("*"):
            if (
                path.is_file()
                and path.name != ".gitkeep"
                and path.relative_to(root).as_posix() not in checksums
            ):
                raise ValueError(f"Archive contains an unchecked file: {path.relative_to(root)}")
