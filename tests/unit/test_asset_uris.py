"""New asset URI schemes + per-backend URDF variant resolution."""

from pathlib import Path

import pytest

from alpha_gym.assets import registry as ar
from alpha_gym.simulations.embodiments import get as get_embodiment
from alpha_gym.simulations.embodiments import resolve_urdf


def test_maniskill_asset_uri():
    mani_skill = pytest.importorskip("mani_skill")
    path = ar.resolve("maniskill_asset://robots/panda/panda_v2.urdf")
    assert path.exists()
    assert path.name == "panda_v2.urdf"


def test_partnet_uri_resolves_when_downloaded():
    path_root = Path.home() / ".maniskill" / "data" / "partnet_mobility" / "dataset"
    if not path_root.exists():
        pytest.skip("partnet assets not downloaded")
    some_id = next(p.name for p in path_root.iterdir() if p.is_dir())
    path = ar.resolve(f"partnet://{some_id}")
    assert path.name == "mobility.urdf" and path.exists()


def test_partnet_uri_missing_gives_actionable_error():
    with pytest.raises(FileNotFoundError, match="download_asset"):
        ar.resolve("partnet://999999999")


def test_pybullet_data_uri():
    pytest.importorskip("pybullet_data")
    path = ar.resolve("pybullet_data://franka_panda/panda.urdf")
    assert path.exists()


def test_franka_urdf_variant_per_backend():
    pytest.importorskip("pybullet_data")
    emb = get_embodiment("franka")
    ms = resolve_urdf(emb, "maniskill")
    pb = resolve_urdf(emb, "pybullet")
    assert ms.endswith("panda_v2.urdf")            # default path
    assert pb.endswith("franka_panda/panda.urdf")  # obj-mesh variant
    assert Path(pb).exists()
