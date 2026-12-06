"""Portable validation of the native MobilePush launcher inputs."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from alpha_gym.simulations.isaac.mobile_push import serve
from alpha_gym.simulations.isaac.mobile_push.config import load_paths


@pytest.mark.parametrize("explicit", [False, True])
def test_behavior_assets_and_appdata_can_have_different_roots(tmp_path, explicit):
    config_file = tmp_path / "mobile-push.yaml"
    config_file.write_text(
        "schema_version: 1\npaths:\n"
        "  archive_root: archive\n  behavior_deps_root: appdata\n  autolife_sim_root: robot\n"
        + ("  behavior_data: dataset\n" if explicit else ""),
        encoding="utf-8",
    )
    config = load_paths(config_file)
    dataset = tmp_path / ("dataset" if explicit else "appdata/behavior_data")
    (dataset / "behavior-1k-assets/scenes").mkdir(parents=True)
    (dataset / "omnigibson.key").touch()
    assert config.behavior_data == dataset
    assert config.paths["behavior_deps_root"] == tmp_path / "appdata"
    assert config.checks()["behavior_scenes"][1]
    assert config.checks()["dataset_key_presence_only"][1]


@pytest.mark.parametrize(
    ("system", "arch", "approved", "missing", "expected"),
    [
        ("Windows", "AMD64", True, False, True),
        ("Linux", "x86_64", True, False, True),
        ("Linux", "aarch64", True, False, False),
        ("Windows", "AMD64", False, False, False),
        ("Windows", "AMD64", True, True, False),
    ],
)
def test_mobile_push_preflight_preserves_native_platform_license_and_asset_gates(
    monkeypatch, system, arch, approved, missing, expected
):
    monkeypatch.setattr(serve.platform, "system", lambda: system)
    monkeypatch.setattr(serve.platform, "machine", lambda: arch)
    monkeypatch.setattr(serve, "inspect_environment", lambda: {"blockers": []})
    versions = {"omnigibson": "3.9.0", "bddl": "3.7.0"}
    monkeypatch.setattr(serve, "version", versions.__getitem__)
    monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "YES" if approved else "NO")
    paths = SimpleNamespace(checks=lambda: {"behavior_scenes": (Path("assets"), not missing)})
    report = serve._preflight(paths)
    assert report["can_attempt_launch"] is expected
    assert bool(report["blockers"]) is not expected


def test_mobile_push_preflight_preserves_engine_and_dependency_failures(monkeypatch):
    monkeypatch.setattr(serve.platform, "system", lambda: "Windows")
    monkeypatch.setattr(serve.platform, "machine", lambda: "AMD64")
    monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "YES")
    monkeypatch.setattr(serve, "inspect_environment", lambda: {"blockers": ["engine unavailable"]})
    versions = {"omnigibson": "3.9.3", "bddl": "3.7.0"}
    monkeypatch.setattr(serve, "version", versions.__getitem__)
    report = serve._preflight(SimpleNamespace(checks=dict))
    assert not report["can_attempt_launch"]
    assert report["blockers"] == [
        "engine unavailable",
        "MobilePush targets omnigibson 3.9.0; installed: 3.9.3",
    ]


@pytest.mark.parametrize("value", ["null", "[]", "42", '""'])
def test_mobile_push_rejects_invalid_optional_asset_path(tmp_path, value):
    config_file = tmp_path / "mobile-push.yaml"
    config_file.write_text(
        "schema_version: 1\npaths:\n"
        "  archive_root: archive\n  behavior_deps_root: appdata\n  autolife_sim_root: robot\n"
        f"  behavior_data: {value}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Missing or invalid MobilePush path: behavior_data"):
        load_paths(config_file)
