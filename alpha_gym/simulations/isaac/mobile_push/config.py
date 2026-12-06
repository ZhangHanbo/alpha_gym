"""Resolve the runtime inputs explicitly supplied by the host operator."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

_PATHS = ("archive_root", "behavior_deps_root", "autolife_sim_root")


def data_path(filename: str) -> Path:
    return Path(__file__).resolve().parent / "data" / filename


@dataclass(frozen=True)
class PathConfig:
    source_file: Path
    paths: Mapping[str, Path]

    @property
    def behavior_data(self) -> Path:
        return self.paths.get("behavior_data", self.paths["behavior_deps_root"] / "behavior_data")

    def checks(self) -> dict[str, tuple[Path, bool]]:
        behavior_data = self.behavior_data
        autolife = self.paths["autolife_sim_root"]
        archive_root = self.paths["archive_root"]
        targets = {
            "archive_manifest": archive_root / "manifest.json",
            "archive_checksums": archive_root / "checksums.json",
            "behavior_scenes": behavior_data / "behavior-1k-assets/scenes",
            "dataset_key_presence_only": behavior_data / "omnigibson.key",
            "autolife_robot_usd": autolife / "src/asset/usd/autolife/autolife.usd",
            "autolife_drive_source": autolife
            / "src/autolife_simulation/scripts/load_behavior_scene_with_autolife.py",
            "autolife_drive_config": autolife / "src/autolife_simulation/config/autolife.json",
        }
        return {
            name: (path, path.is_dir() if name == "behavior_scenes" else path.is_file())
            for name, path in targets.items()
        }


def load_paths(config_file: str | Path) -> PathConfig:
    try:
        import yaml
    except ImportError as exc:
        raise ValueError("Install Alpha Gym and PyYAML for MobilePush path configuration") from exc

    source = Path(config_file).expanduser().resolve()
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or type(data.get("schema_version")) is not int
        or data["schema_version"] != 1
    ):
        raise ValueError("Expected a MobilePush path config with schema_version: 1")
    values = data.get("paths")
    if not isinstance(values, dict):
        raise ValueError("Expected a MobilePush paths mapping")

    resolved = {}
    for name in (*_PATHS, "behavior_data"):
        if name == "behavior_data" and name not in values:
            continue
        value = values.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing or invalid MobilePush path: {name}")
        path = Path(value).expanduser()
        resolved[name] = (source.parent / path).resolve()
    return PathConfig(source, MappingProxyType(resolved))
