import pytest

from alpha_gym.scenes import SceneSpec
from alpha_gym.scenes.support import UnsupportedSceneError, assert_supported, supported_backends


@pytest.mark.parametrize("name", ["dual_franka", "dual_flexiv_umi3"])
def test_dual_arm_capabilities(name):
    assert supported_backends(name) == ["pybullet"]


def test_single_arm_component_does_not_advertise_a_standalone_environment():
    assert supported_backends("franka") == []


def test_scene_gate_matches_retained_runtime():
    scene = SceneSpec.from_library("causal_dual_franka_v1")
    assert_supported(scene, "pybullet")
    with pytest.raises(ValueError, match="unknown backend"):
        assert_supported(scene, "maniskill")
    with pytest.raises(UnsupportedSceneError):
        assert_supported(SceneSpec(name="empty"), "pybullet")
