"""make_backend forwards spec.horizon as max_episode_steps.

Uses a kwargs-capturing stub in place of ManiSkillBackend — no sim spawned.
The audited bug: PickCube's registered TimeLimit (50) silently truncated
every episode while specs declared horizon 120.
"""

import pytest

import alpha_gym.simulations.maniskill_backend as msb
from alpha_gym.benchmarks import get
from alpha_gym.benchmarks._spec import make_backend


class _Capture:
    captured = None

    def __init__(self, **kwargs):
        _Capture.captured = kwargs


@pytest.fixture()
def capture_backend(monkeypatch):
    monkeypatch.setattr(msb, "ManiSkillBackend", _Capture)
    _Capture.captured = None
    return _Capture


def test_horizon_forwarded(capture_backend):
    spec = get("object_centric.franka_tabletop")
    make_backend(spec)
    assert capture_backend.captured["max_episode_steps"] == spec.horizon


def test_explicit_sim_kwargs_win(capture_backend, monkeypatch):
    spec = get("object_centric.franka_tabletop")
    monkeypatch.setitem(spec.sim_kwargs, "max_episode_steps", 33)
    make_backend(spec)
    assert capture_backend.captured["max_episode_steps"] == 33
