"""Exercise the actual post-settling fault path with the isolated LIBERO runtime."""

import os
from dataclasses import asdict

import numpy as np
import pytest

from alpha_gym.data_engine.cases import validate
from alpha_gym.data_engine.datasets.verify import verify
from alpha_gym.data_engine.execution import host
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs
from alpha_gym.data_engine.privileged.evaluate import evaluate_teacher
from alpha_gym.data_engine.rua.release import _eligible
from alpha_gym.data_engine.tasks.manifest import _record
from alpha_gym.data_engine.util import read


@pytest.mark.skipif(
    os.getenv("ALPHA_GYM_TEST_LIBERO_CLASSIC") != "1", reason="Requires the pinned Classic runtime"
)
@pytest.mark.parametrize("ordinal", [2, 3])
def test_delayed_book_ejection_uses_detached_physics(ordinal):
    from alpha_gym.data_engine.privileged import libero, passive

    row = _record("libero_classic/libero_90/78", ordinal, "train")
    with host.open_case(validate(row)) as env:
        env.reset()
        sim = libero._sim(env)
        fields = ("qpos", "qvel", "qacc_warmstart", "ctrl")
        before = {name: getattr(sim.data, name).copy() for name in fields}
        clock = sim.data.time
        forecast = passive.first_interval_failure(sim)
        assert passive.first_interval_failure(sim) == forecast
        proof = libero.audit(env)
        assert sim.data.time == clock
        for name, values in before.items():
            np.testing.assert_array_equal(getattr(sim.data, name), values)
        # Contact instability varies with floating-point implementation.
        # A solver that stays stable must not be rejected by task or seed.
        if not libero.settling_failure(sim, env._backend.sampled_initial_qpos):
            assert proof.get("unstable_reset") == forecast
        if forecast:
            assert 1 <= forecast["probe_step"] <= 25
            assert forecast["reason"] in ("uncommanded_ejection", "solver_reset")


@pytest.mark.skipif(
    os.getenv("ALPHA_GYM_TEST_LIBERO_CLASSIC") != "1", reason="Requires the pinned Classic runtime"
)
def test_unstable_reset_never_reaches_dispatch_or_training(tmp_path, monkeypatch):
    from alpha_gym.data_engine.privileged import libero

    # Inject an instability independent of solver/architecture. Use a real
    # simulator, camera recorder, verifier, and teacher for the rest.
    monkeypatch.setattr(libero, "settling_failure", lambda sim, sampled: dict(max_speed_m_s=17.0))
    monkeypatch.setattr(host, "dispatch", lambda *a, **k: pytest.fail("sent an action"))
    profile = "benchmark_rgb"
    ref = "libero_classic/libero_90/21"
    row = _record(ref, 0, "train")
    program = asdict(
        next(iter(programs("burner_start_place", profile, registry("libero_classic", profile), {})))
    )
    path = tmp_path / "public_attempt"
    result = host.attempt(row, path, profile=profile, frozen=program, phase="pilot")
    assert verify(path)["digest"] == result["digest"]
    assert read(path / "audit.json")["unstable_reset"]["max_speed_m_s"] == 17.0
    assert not result["qualified"] and not result["success"]
    assert result["status"] == "layout_rejected"
    assert result["decisions"] == result["steps"] == result["calls"] == 0
    assert not _eligible(path, row, result)
    teacher = evaluate_teacher(validate(row), row=row, directory=tmp_path / "expert", k=1)
    assert teacher["status"] == "rejected" and teacher["reason"] == "unstable_reset"
    assert not teacher["attempted"]
