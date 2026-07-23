"""Asset registry: URI/sha256/license/sim_format records.

Resolution order for `resolve(uri)`:
1. If the URI is `submodule://<sub>/<rel>`, return the absolute path
   inside `third_party/<sub>/<rel>` (no download).
2. If the URI is `file://<abs>`, return the absolute path as-is.
3. If the URI is `http(s)://...` and the asset isn't already cached
   under `~/.alpha_gym/cache/`, download + sha256-verify, then return the path.

This file is the single source of truth for asset locations and licenses.
Per the asset-registry plan, NEVER vendor-copy mesh/URDF/USD files into the
repo when a `third_party/` submodule already provides them.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(os.environ.get("ALPHA_GYM_ASSET_CACHE", str(Path.home() / ".alpha_gym" / "cache")))


@dataclass(frozen=True)
class AssetRecord:
    name: str
    uri: str
    sim_format: str           # "urdf" | "usd" | "mjcf" | "mesh" | "dataset"
    license: str              # SPDX identifier or "CC-BY-4.0", "CC-BY-NC-4.0", etc.
    sha256: Optional[str] = None
    size_bytes: Optional[int] = None
    notes: str = ""


# Default registry — extended at runtime by `register()` and serialized to
# `assets/provenance.yaml`. Entries here are the M2.5-vetted ones surfaced
# through the submodules; per-direction tasks may add more.
_DEFAULT: Dict[str, AssetRecord] = {
    "panda_v2_urdf": AssetRecord(
        name="panda_v2_urdf",
        uri="submodule://ManiSkill/mani_skill/assets/robots/panda/panda_v2.urdf",
        sim_format="urdf",
        license="Apache-2.0",
        notes="Franka Panda URDF shipped with ManiSkill.",
    ),
    "leap_hand_urdf": AssetRecord(
        name="leap_hand_urdf",
        uri="submodule://LEAP_Hand_Sim/assets/leap_hand/robot.urdf",
        sim_format="urdf",
        license="MIT",
        notes="LEAP Hand URDF (RSS 2023, CMU).",
    ),
    "stretch_mjcf": AssetRecord(
        name="stretch_mjcf",
        uri="submodule://stretch_mujoco/stretch_mujoco/models/stretch.xml",
        sim_format="mjcf",
        license="Apache-2.0",
        notes="Stretch-3 MuJoCo XML from hello-robot/stretch_mujoco.",
    ),
    "ycb_meshes": AssetRecord(
        name="ycb_meshes",
        uri="https://huggingface.co/datasets/haosulab/ManiSkill_YCB/resolve/main/ycb_meshes.zip",
        sim_format="dataset",
        license="CC-BY-4.0",
        notes="YCB object meshes; ManiSkill's lazy downloader handles installation.",
    ),
    "partnet_mobility_index": AssetRecord(
        name="partnet_mobility_index",
        uri="https://sapien.ucsd.edu/api/dataset/partnet_mobility/index.json",
        sim_format="dataset",
        license="CC-BY-NC-4.0",
        notes=(
            "PartNet-Mobility — research-only license; flag for any commercial use. "
            "Per-id assets fetched on demand by ManiSkill's loader."
        ),
    ),
    "dexgraspnet_dataset": AssetRecord(
        name="dexgraspnet_dataset",
        uri="https://huggingface.co/datasets/PKU-EPIC/DexGraspNet/resolve/main/dexgraspnet.tar.gz",
        sim_format="dataset",
        license="MIT",
        notes="DexGraspNet 1.0 grasps (~5GB); v2 fetched separately when needed.",
    ),
    "robocasa_kitchens": AssetRecord(
        name="robocasa_kitchens",
        uri="submodule://RoboCasa/robocasa/models/assets",
        sim_format="dataset",
        license="MIT",
        notes="RoboCasa kitchen scenes; full asset bundle pulled by RoboCasa's downloader.",
    ),
}


_REGISTRY: Dict[str, AssetRecord] = dict(_DEFAULT)


def register(record: AssetRecord) -> None:
    """Add or replace a record in the in-process registry."""
    _REGISTRY[record.name] = record


def all_records() -> Dict[str, AssetRecord]:
    return dict(_REGISTRY)


def resolve(uri_or_name: str) -> Path:
    """Resolve a URI or registered name to an absolute path on disk.

    Pulls from `third_party/` first, then `file://`, then HTTP cache.
    """
    record = _REGISTRY.get(uri_or_name)
    uri = record.uri if record is not None else uri_or_name

    if uri.startswith("submodule://"):
        rest = uri[len("submodule://"):]
        path = REPO_ROOT / "third_party" / rest
        if not path.exists():
            raise FileNotFoundError(
                f"Submodule asset missing: {path} — run "
                "`git submodule update --init --recursive`."
            )
        return path

    if uri.startswith("file://"):
        return Path(uri[len("file://"):])

    if uri.startswith(("http://", "https://")):
        return _fetch_http(uri, expected_sha256=record.sha256 if record else None)

    raise ValueError(f"Unsupported asset URI scheme: {uri}")


def _fetch_http(url: str, *, expected_sha256: Optional[str] = None) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(url.encode()).hexdigest()[:16]
    suffix = Path(url).suffix or ".bin"
    target = CACHE_DIR / f"{digest}{suffix}"
    if target.exists():
        return target
    tmp = target.with_suffix(target.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    if expected_sha256:
        actual = _hash_file(tmp)
        if actual != expected_sha256:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"sha256 mismatch for {url}: expected {expected_sha256}, got {actual}"
            )
    tmp.rename(target)
    return target


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_provenance_yaml(path: Optional[Path] = None) -> Path:
    """Serialize the current in-process registry to a YAML file."""
    target = Path(path) if path else REPO_ROOT / "alpha_gym" / "assets" / "provenance.yaml"
    payload = {
        name: {
            "uri": rec.uri,
            "sim_format": rec.sim_format,
            "license": rec.license,
            "sha256": rec.sha256,
            "size_bytes": rec.size_bytes,
            "notes": rec.notes,
        }
        for name, rec in _REGISTRY.items()
    }
    with target.open("w") as fh:
        yaml.safe_dump(payload, fh, sort_keys=True)
    return target
