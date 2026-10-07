"""Fault injection at each lifecycle boundary must release the simulator."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from alpha_gym.baselines.data_gen import generators


@pytest.mark.parametrize("failure", ["start", "rollout", "stop", "close", None])
def test_teleop_releases_backend(monkeypatch, failure):
    backend = Mock()
    driver = Mock()
    episode = object()
    rollout = Mock(return_value=episode)
    monkeypatch.setattr(generators, "_rollout", rollout)
    if failure == "rollout":
        rollout.side_effect = RuntimeError("rollout")
    elif failure == "close":
        backend.close.side_effect = RuntimeError("close")
    elif failure:
        getattr(driver, failure).side_effect = RuntimeError(failure)
    generator = generators.TeleopGenerator(SimpleNamespace(), driver, backend_factory=lambda: backend)
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            generator.generate(seed=0)
    else:
        assert generator.generate(seed=0) is episode
    backend.close.assert_called_once()
    assert driver.stop.call_count == (0 if failure == "start" else 1)


def test_cleanup_preserves_primary_error(monkeypatch):
    backend, driver = Mock(), Mock()
    backend.close.side_effect = RuntimeError("secondary close")
    driver.stop.side_effect = RuntimeError("secondary stop")
    monkeypatch.setattr(generators, "_rollout", Mock(side_effect=ValueError("primary rollout")))
    with pytest.raises(ValueError, match="primary rollout"):
        generators.TeleopGenerator(SimpleNamespace(), driver, backend_factory=lambda: backend).generate(
            seed=0
        )
    backend.close.assert_called_once()
    driver.stop.assert_called_once()


def test_scripted_policy_binding_failure_releases_backend():
    backend, policy = Mock(), Mock()
    policy.bind.side_effect = RuntimeError("bind")
    with pytest.raises(RuntimeError, match="bind"):
        generators.ScriptedGenerator(SimpleNamespace(), policy, backend_factory=lambda: backend).generate(
            seed=0
        )
    backend.close.assert_called_once()
