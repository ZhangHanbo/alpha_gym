from pathlib import Path

import pytest

from alpha_gym.assets import registry as ar
from alpha_gym.simulations.embodiments import get, resolve_urdf


def test_pybullet_and_packaged_asset_uris():
    assert ar.resolve("pybullet_data://franka_panda/panda.urdf").is_file()
    assert ar.resolve("local://alpha_gym/assets/textures/flexiv_powder_coat_v1.png").is_file()


@pytest.mark.parametrize("name", ["franka", "dual_franka", "dual_flexiv_umi3"])
def test_retained_urdf_resolution(name):
    assert Path(resolve_urdf(get(name), "pybullet")).is_file()
    with pytest.raises(ValueError, match="unsupported backend"):
        resolve_urdf(get(name), "maniskill")


@pytest.mark.parametrize("uri", ["partnet://1000", "maniskill_asset://robots/panda/panda_v2.urdf"])
def test_removed_asset_routes_fail_explicitly(uri):
    with pytest.raises(ValueError, match="Unsupported asset URI"):
        ar.resolve(uri)
