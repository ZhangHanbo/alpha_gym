"""Shared pytest fixtures + auto-skip rules."""

import os
import sys
from pathlib import Path

import pytest

# Ensure the repo root is on PYTHONPATH for ``import alpha_gym`` regardless
# of where pytest is invoked from. Tests run with the user's ``maniskill``
# env, where the system PYTHONPATH may point at unrelated site-packages.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Enable the software-Vulkan (lavapipe) fallback for the WHOLE test session,
# BEFORE any test can import sapien: the Vulkan loader/sapien context latches
# the ICD list at first use, so a late fix cannot rescue a poisoned process.
# Inert on machines with working GPU Vulkan.
from alpha_gym.simulations.headless import enable_software_rendering_fallback  # noqa: E402

enable_software_rendering_fallback()


@pytest.fixture
def tmp_dataset_root(tmp_path: Path) -> Path:
    """Empty directory for a LeRobot v2 dataset."""
    return tmp_path / "ds"


@pytest.fixture
def deterministic_rng():
    import numpy as np
    return np.random.default_rng(42)


@pytest.fixture(scope="session")
def maniskill_backend_factory():
    """Factory for live CPU-sim ManiSkill backends in gated tests.

    Enables the lavapipe software-rendering fallback (inert on boxes with
    working GPU Vulkan) and skips the test module cleanly when no render
    device of any kind is available.
    """
    pytest.importorskip("mani_skill")
    from alpha_gym.simulations.headless import enable_software_rendering_fallback

    enable_software_rendering_fallback()

    from alpha_gym.simulations.embodiments import get as get_embodiment
    from alpha_gym.simulations.maniskill_backend import ManiSkillBackend

    def _make(env_id: str = "PickCube-v1", *, embodiment: str = "franka", **kwargs):
        kwargs.setdefault("obs_mode", "state")
        kwargs.setdefault("control_mode", "pd_ee_delta_pose")
        kwargs.setdefault("max_episode_steps", 120)
        try:
            return ManiSkillBackend(
                embodiment=get_embodiment(embodiment), env_id=env_id, **kwargs
            )
        except RuntimeError as exc:
            if "device" in str(exc).lower() or "vulkan" in str(exc).lower():
                pytest.skip(f"no usable render device: {exc}")
            raise

    return _make
