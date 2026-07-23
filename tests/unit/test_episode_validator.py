"""Episode + dataset validator unit tests."""

import numpy as np
import pytest

from alpha_gym.baselines.data_gen.validator import ValidationError, validate_episode
from alpha_gym.baselines.dataset_io import Episode


def _ok_episode(T: int = 5, qdim: int = 7, adim: int = 8) -> Episode:
    return Episode(
        qpos=np.zeros((T, qdim), dtype=np.float32),
        action=np.zeros((T, adim), dtype=np.float32),
    )


def test_validates_minimal_episode():
    validate_episode(_ok_episode())


def test_reject_missing_qpos():
    ep = _ok_episode()
    ep.qpos = None  # type: ignore[assignment]
    with pytest.raises(ValidationError, match="missing required array"):
        validate_episode(ep)


def test_reject_length_mismatch():
    ep = _ok_episode(T=5)
    ep.action = np.zeros((4, 8), dtype=np.float32)
    with pytest.raises(ValidationError, match="length mismatch"):
        validate_episode(ep)


def test_reject_zero_steps():
    ep = Episode(qpos=np.zeros((0, 7), dtype=np.float32),
                 action=np.zeros((0, 8), dtype=np.float32))
    with pytest.raises(ValidationError, match="zero steps"):
        validate_episode(ep)


def test_reject_nan_in_qpos():
    ep = _ok_episode()
    ep.qpos[2, 3] = float("nan")
    with pytest.raises(ValidationError, match="non-finite"):
        validate_episode(ep)


def test_reject_optional_length_mismatch():
    ep = _ok_episode(T=5)
    ep.gripper = np.zeros(3, dtype=np.float32)
    with pytest.raises(ValidationError, match="gripper"):
        validate_episode(ep)


def test_require_success_blocks_failed_episode():
    ep = _ok_episode()
    ep.success = False
    with pytest.raises(ValidationError, match="unsuccessful"):
        validate_episode(ep, require_success=True)


def test_image_length_check():
    ep = _ok_episode(T=5)
    ep.rgb = np.zeros((4, 8, 8, 3), dtype=np.uint8)  # wrong T
    with pytest.raises(ValidationError, match="rgb length"):
        validate_episode(ep)
