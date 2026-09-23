"""Keep the retained physics engine aligned with the frozen traces."""

from importlib.metadata import version


def test_pybullet_version_pin():
    assert version("pybullet") == "3.2.7"
