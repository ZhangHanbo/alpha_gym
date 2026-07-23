"""Asset registry sanity tests."""

from alpha_gym.assets.registry import AssetRecord, all_records, register, resolve


def test_default_records_present():
    names = set(all_records().keys())
    must_have = {"panda_v2_urdf", "leap_hand_urdf", "stretch_mjcf",
                 "ycb_meshes", "partnet_mobility_index", "robocasa_kitchens"}
    missing = must_have - names
    assert not missing, f"missing seed assets: {missing}"


def test_resolve_submodule_uri():
    p = resolve("panda_v2_urdf")
    assert "third_party/ManiSkill" in str(p) or "third_party\\ManiSkill" in str(p)


def test_register_overwrites_in_place():
    rec1 = AssetRecord(name="__roundtrip_test__", uri="file:///tmp/x",
                       sim_format="urdf", license="MIT")
    register(rec1)
    assert all_records()["__roundtrip_test__"].uri == "file:///tmp/x"
    rec2 = AssetRecord(name="__roundtrip_test__", uri="file:///tmp/y",
                       sim_format="urdf", license="MIT")
    register(rec2)
    assert all_records()["__roundtrip_test__"].uri == "file:///tmp/y"


def test_resolve_unknown_uri_raises():
    import pytest
    with pytest.raises(ValueError):
        resolve("not-a-known-name-or-uri")
