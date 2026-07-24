"""Capability gate: honest refusal with actionable suggestions."""

import pytest

from alpha_gym.scenes.spec import EntitySpec, RobotSpec, SceneSpec
from alpha_gym.scenes.support import (
    UnsupportedRobotError,
    UnsupportedSceneError,
    assert_supported,
    supported_backends,
)


def _scene(embodiment="franka", entities=()):
    return SceneSpec(name="t", robots=[RobotSpec(name="arm", embodiment=embodiment)],
                     entities=list(entities))


def test_franka_supported_on_both_runnable_backends():
    pytest.importorskip("mani_skill")
    pytest.importorskip("pybullet_data")
    backends = supported_backends("franka")
    assert "maniskill" in backends
    assert "pybullet" in backends


def test_leap_unsupported_on_maniskill_names_alternatives():
    pytest.importorskip("mani_skill")
    with pytest.raises(UnsupportedRobotError) as exc_info:
        assert_supported(_scene("leap"), "maniskill")
    msg = str(exc_info.value)
    assert "leap" in msg and "maniskill" in msg
    # Message must be actionable: either lists working backends or says how to add one.
    assert "Supported backends" in msg or "add a URDF" in msg


def test_typo_uid_gets_close_match_suggestion(monkeypatch):
    pytest.importorskip("mani_skill")
    from alpha_gym.simulations.embodiments import franka

    spec = franka.franka_spec()
    monkeypatch.setitem(spec.extras, "maniskill_robot_uids", "pnda")
    monkeypatch.setattr(
        "alpha_gym.simulations.embodiments.REGISTRY", {"franka": lambda: spec}
    )
    with pytest.raises(UnsupportedRobotError, match="did you mean"):
        assert_supported(_scene("franka"), "maniskill")


def test_unknown_backend_rejected():
    with pytest.raises(ValueError, match="unknown backend"):
        assert_supported(_scene(), "mujoco")


def test_missing_scene_asset_is_actionable():
    scene = _scene(entities=[
        EntitySpec(name="cab", type="urdf", uri="partnet://999999999")])
    pytest.importorskip("mani_skill")
    with pytest.raises(UnsupportedSceneError, match="unresolvable"):
        assert_supported(scene, "maniskill")


def test_glb_mesh_scene_rejected_for_pybullet(tmp_path):
    pytest.importorskip("pybullet_data")
    glb = tmp_path / "obj.glb"
    glb.write_bytes(b"glTF")
    scene = _scene(entities=[
        EntitySpec(name="m", type="mesh", uri=str(glb))])
    with pytest.raises(UnsupportedSceneError, match="obj/stl/dae"):
        assert_supported(scene, "pybullet")
