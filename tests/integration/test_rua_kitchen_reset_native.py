"""Check pretraining reset equivalence across the three native camera configurations."""

import os

import pytest

from alpha_gym import make_env
from alpha_gym.data_engine.cases import validate
from alpha_gym.data_engine.privileged.state import state
from alpha_gym.data_engine.tasks.bindings import camera_case
from alpha_gym.data_engine.tasks.manifest import _record
from alpha_gym.data_engine.util import digest

pytestmark = pytest.mark.skipif(
    os.getenv("ALPHA_GYM_TEST_ROBOCASA365") != "1",
    reason="Requires the isolated RoboCasa365 runtime and kitchen assets",
)


def test_counter_regions_preserve_seeded_state_in_independent_kitchens():
    # Two valid countertop placements. Upstream uses a set of XML elements
    # whose iteration order is independent of the reset seed.
    case = validate(_record("robocasa365/TurnSinkSpout", 0, "train"))
    signatures = []
    for profile in ("robot_rgbd", "benchmark_rgb", "state_only"):
        projected = camera_case(case, profile)
        with make_env(projected) as env:
            obs, info = env.reset()
            assert info["identity"]["counter_region_order"] == "offset_size/v1"
            assert info["seed"] == case.seed
            signatures.append((obs["instruction"], digest(state(env, info)), info["reset_sha256"]))
    assert len(set(signatures)) == 1
