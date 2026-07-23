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


@pytest.fixture
def tmp_dataset_root(tmp_path: Path) -> Path:
    """Empty directory for a LeRobot v2 dataset."""
    return tmp_path / "ds"


@pytest.fixture
def deterministic_rng():
    import numpy as np
    return np.random.default_rng(42)
