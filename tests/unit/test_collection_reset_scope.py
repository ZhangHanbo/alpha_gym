"""Keep the pre-existing consumer path independent of the new training runtime."""

import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from alpha_gym.benchmarks import libero_reset
from alpha_gym.benchmarks.libero_classic import adapter as classic
from alpha_gym.benchmarks.libero_pro import adapter as pro


def environment(backend, **kwargs):
    case = dict(env_id="libero_classic", protocol_id=None, instance=None)
    case.update(kwargs)
    return SimpleNamespace(case=SimpleNamespace(**case), _backend=backend)


def test_scope_is_narrow_and_restores_identity_after_errors():
    a, b = object(), object()
    with libero_reset.training_scope(environment(a)):
        assert libero_reset.selected(a)
        assert not libero_reset.selected(b)
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert not pool.submit(libero_reset.selected, a).result()
        with pytest.raises(RuntimeError), libero_reset.training_scope(environment(b)):
            assert libero_reset.selected(b)
            assert not libero_reset.selected(a)
            raise RuntimeError("controller failed")
        assert libero_reset.selected(a)
        assert not libero_reset.selected(b)
    assert not libero_reset.selected(a)


@pytest.mark.parametrize("options", [{"instance": 0}, {"protocol_id": "native"}, {"env_id": "other"}])
def test_do_not_enable_for_other_backends_or_saved_cases(options):
    adapter = object()
    with libero_reset.training_scope(environment(adapter, **options)):
        assert not libero_reset.selected(adapter)


class StopAtReset(Exception):
    """Stop before a simulator, camera, or native state is needed."""


@pytest.mark.parametrize("edition", ["libero_classic", "libero_pro"])
@pytest.mark.parametrize("training,saved", [(False, False), (True, False), (True, True), (False, True)])
def test_only_explicit_seeded_training_uses_training_reset(monkeypatch, edition, training, saved):
    native = Mock()
    training_reset = Mock(side_effect=StopAtReset())
    monkeypatch.setattr(libero_reset, "reset_training", training_reset)
    state = object() if saved else None
    if edition == "libero_classic":
        env = classic.ClassicLibero({"suite": "libero_goal", "image_size": 32}, "scene", state, "move")
        module = ModuleType("libero.libero.envs")
        monkeypatch.setattr(module, "OffScreenRenderEnv", Mock(return_value=native), raising=False)
        monkeypatch.setitem(sys.modules, module.__name__, module)
        upstream = native.reset
        upstream.side_effect = StopAtReset()
    else:
        env = pro._LiberoPro.__new__(pro._LiberoPro)
        env._state, env._native = state, native
        upstream = Mock(side_effect=StopAtReset())
        monkeypatch.setattr(pro, "_native_reset", upstream)
    allowed = training and not saved
    scope = libero_reset.training_scope(environment(env, env_id=edition)) if training else nullcontext()
    with pytest.raises(StopAtReset), scope:
        env.reset(seed=12)
    assert training_reset.call_count == int(allowed)
    assert upstream.call_count == int(not allowed)
    assert not libero_reset.selected(env)
