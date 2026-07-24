"""Gated: the planned expert succeeds on ManiSkill too (two-sim proof)."""

import numpy as np
import pytest

pytestmark = [pytest.mark.requires_maniskill, pytest.mark.slow]


def test_expert_succeeds_on_maniskill(tmp_path):
    pytest.importorskip("mani_skill")
    pytest.importorskip("mplib")
    from alpha_gym.simulations.headless import enable_software_rendering_fallback

    enable_software_rendering_fallback()

    from alpha_gym.baselines.data_gen import collect
    from alpha_gym.benchmarks import get
    from alpha_gym.planning.experts import PickCubeExpert

    spec = get("object_centric.franka_tabletop")
    spec.sim_kwargs["obs_mode"] = "state"      # headless: no camera pipeline
    try:
        ds = collect(
            "object_centric.franka_tabletop", method="scripted",
            policy=PickCubeExpert(), out=tmp_path / "demos",
            n_episodes=1, seeds=[0],
        )
    except RuntimeError as exc:
        if "device" in str(exc).lower() or "vulkan" in str(exc).lower():
            pytest.skip(f"no usable render device: {exc}")
        raise
    finally:
        spec.sim_kwargs.pop("obs_mode", None)

    assert len(ds.episodes) == 1
    ep = ds.episodes[0]
    assert ep.success is True
    assert ep.successes.any()
    assert int(np.argmax(ep.successes)) < ep.length
