"""Wrap-smoke tests: each submodule under third_party/ has its tree intact.

These tests do NOT import upstream Python code (which would require their full
dependency stacks). They just verify the submodule was cloned and the file
tree we depend on is present. Heavier integration smokes live in the per-task
test modules under tests/tasks/.
"""

from pathlib import Path

import pytest

THIRD_PARTY = Path(__file__).resolve().parents[2] / "third_party"


@pytest.mark.parametrize(
    "submodule, sentinel",
    [
        ("ManiSkill", "mani_skill"),
        ("LEAP_Hand_Sim", "assets"),
        ("LIBERO", "libero"),
        ("RoboCasa", "robocasa"),
        ("stretch_mujoco", "stretch_mujoco"),
    ],
)
def test_submodule_present(submodule: str, sentinel: str) -> None:
    sub = THIRD_PARTY / submodule
    assert sub.is_dir(), f"submodule missing: {sub} (run `git submodule update --init --recursive`)"
    assert (sub / sentinel).exists(), f"{sub}/{sentinel} missing — submodule looks empty"
