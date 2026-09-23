"""Assets required by the retained dual-arm environments."""

import pytest

from alpha_gym.assets.registry import AssetRecord, all_records, register, resolve


def test_default_records_present():
    assert {"panda_urdf", "dual_flexiv_umi3_urdf", "flexiv_powder_coat_v1"} <= set(all_records())
    assert not ({"leap_hand_urdf", "stretch_mjcf", "robocasa_kitchens"} & set(all_records()))


def test_resolve_robot_assets():
    for name in ("panda_urdf", "dual_flexiv_umi3_urdf"):
        assert resolve(name).is_file()


def test_register_overwrites_in_place():
    register(AssetRecord(name="__roundtrip_test__", uri="file:///tmp/x", sim_format="urdf", license="MIT"))
    register(AssetRecord(name="__roundtrip_test__", uri="file:///tmp/y", sim_format="urdf", license="MIT"))
    assert all_records()["__roundtrip_test__"].uri == "file:///tmp/y"


def test_resolve_unknown_uri_raises():
    with pytest.raises(ValueError):
        resolve("not-a-known-name-or-uri")
