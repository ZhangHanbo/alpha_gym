"""Pure-logic tests for ManiSkill DR handler machinery (no simulator)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from alpha_gym.simulations.domain_randomization import DRSkip
from alpha_gym.simulations.domain_randomization.maniskill import ManiSkillDRMixin


class _Host(ManiSkillDRMixin):
    """Bare host exposing just the mixin machinery."""


def _host_with_noise(**noise):
    h = _Host()
    h._dr_state_init()
    h._dr_on_reset(seed=7, reconfigured=False)
    h._dr_obs_noise.update(noise)
    return h


def _fake_obs():
    return {
        "sensor_data": {
            "cam": {
                "rgb": torch.full((1, 8, 8, 3), 128, dtype=torch.uint8),
                "depth": torch.full((1, 8, 8, 1), 500, dtype=torch.int16),
            }
        }
    }


def test_rgb_noise_preserves_dtype_and_range():
    h = _host_with_noise(rgb=0.05)
    out = h._dr_postprocess_obs(_fake_obs())
    rgb = out["sensor_data"]["cam"]["rgb"]
    assert rgb.dtype == torch.uint8
    assert int(rgb.min()) >= 0 and int(rgb.max()) <= 255
    # noise actually applied
    assert not torch.equal(rgb, torch.full((1, 8, 8, 3), 128, dtype=torch.uint8))


def test_depth_noise_preserves_int16_nonnegative():
    h = _host_with_noise(depth=0.02)
    out = h._dr_postprocess_obs(_fake_obs())
    depth = out["sensor_data"]["cam"]["depth"]
    assert depth.dtype == torch.int16
    assert int(depth.min()) >= 0


def test_noise_deterministic_under_seed():
    a = _host_with_noise(rgb=0.05)._dr_postprocess_obs(_fake_obs())
    b = _host_with_noise(rgb=0.05)._dr_postprocess_obs(_fake_obs())
    assert torch.equal(a["sensor_data"]["cam"]["rgb"], b["sensor_data"]["cam"]["rgb"])


def test_no_noise_passthrough():
    h = _Host()
    h._dr_state_init()
    obs = _fake_obs()
    out = h._dr_postprocess_obs(obs)
    assert torch.equal(out["sensor_data"]["cam"]["rgb"], obs["sensor_data"]["cam"]["rgb"])


def test_originals_cache_idempotent_targets():
    h = _Host()
    h._dr_state_init()
    value = {"v": 10.0}
    orig1 = h._dr_original("mass", "cube", 0, lambda: value["v"])
    value["v"] = 999.0  # current changed (as after applying once)
    orig2 = h._dr_original("mass", "cube", 0, lambda: value["v"])
    assert orig1 == orig2 == 10.0  # target = original × k stays stable


def test_originals_cache_cleared_on_reconfigure():
    h = _Host()
    h._dr_state_init()
    h._dr_original("mass", "cube", 0, lambda: 1.0)
    h._dr_on_reset(seed=None, reconfigured=True)
    assert h._dr_originals == {}


def test_texture_arrays_valid():
    rng = np.random.default_rng(0)
    for kind in ("checkerboard", "marble", "wood", "white_noise"):
        arr = ManiSkillDRMixin._dr_make_texture_array(kind, rng)
        assert arr.shape == (64, 64, 4)
        assert arr.dtype == np.uint8
    with pytest.raises(DRSkip):
        ManiSkillDRMixin._dr_make_texture_array("no_such_texture", rng)


def test_object_size_is_honest_skip():
    h = _Host()
    h._dr_state_init()
    with pytest.raises(DRSkip, match="scene rebuild"):
        h._dr_object_size(0.8)
