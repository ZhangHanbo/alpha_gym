"""Asset URI resolution and provenance for the retained dual-arm environments."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(os.environ.get("ALPHA_GYM_ASSET_CACHE", str(Path.home() / ".alpha_gym" / "cache")))


@dataclass(frozen=True)
class AssetRecord:
    name: str
    uri: str
    sim_format: str           # "urdf" | "usd" | "mjcf" | "mesh" | "dataset"
    license: str              # SPDX identifier or "CC-BY-4.0", "CC-BY-NC-4.0", etc.
    sha256: str | None = None
    size_bytes: int | None = None
    notes: str = ""


_DEFAULT: dict[str, AssetRecord] = {
    "panda_urdf": AssetRecord(
        name="panda_urdf", uri="pybullet_data://franka_panda/panda.urdf",
        sim_format="urdf", license="Apache-2.0",
        notes="PyBullet-shipped Franka Panda used by both arms.",
    ),
    "dual_flexiv_umi3_urdf": AssetRecord(
        name="dual_flexiv_umi3_urdf",
        uri="local://alpha_gym/assets/r1_dual_flexiv_umi3_lod_v1/urdf/r1_dual_flexiv_umi3.urdf",
        sim_format="urdf", license="see-asset-manifest",
        notes="Frozen R1 / Flexiv / UMI3 visual LOD; source and hashes live in manifest.json.",
    ),
    "flexiv_powder_coat_v1": AssetRecord(
        name="flexiv_powder_coat_v1",
        uri="local://alpha_gym/assets/textures/flexiv_powder_coat_v1.png",
        sim_format="texture", license="project-generated",
        sha256="0a7f3be12e9c0950e63687987a79f449f60ec4c3433e7e0f01598d36886804a4",
        size_bytes=1646425,
        notes="Generated simulation texture, not a manufacturer material scan.",
    ),
}

_REGISTRY: dict[str, AssetRecord] = dict(_DEFAULT)


def register(record: AssetRecord) -> None:
    """Add or replace a record in the in-process registry."""
    _REGISTRY[record.name] = record


def all_records() -> dict[str, AssetRecord]:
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

    if uri.startswith("local://"):
        relative = Path(uri[len("local://"):])
        # Package-owned assets resolve in a wheel without a source checkout.
        path = REPO_ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"packaged asset missing: {path}")
        return path

    if uri.startswith("pybullet_data://"):
        rel = uri[len("pybullet_data://"):]
        import pybullet_data

        path = Path(pybullet_data.getDataPath()) / rel
        if not path.exists():
            raise FileNotFoundError(f"pybullet_data asset missing: {path}")
        return path

    if uri.startswith(("http://", "https://")):
        return _fetch_http(uri, expected_sha256=record.sha256 if record else None)

    raise ValueError(f"Unsupported asset URI scheme: {uri}")


def _fetch_http(url: str, *, expected_sha256: str | None = None) -> Path:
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


def write_provenance_yaml(path: Path | None = None) -> Path:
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
