"""Reset stability is assessed on free joints before either actor moves."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.privileged import passive
from alpha_gym.data_engine.privileged.libero import settling_failure


def _scene():
    model = SimpleNamespace(jnt_type=[3, 0, 2, 0], jnt_qposadr=[0, 1, 8, 9], jnt_dofadr=[0, 1, 7, 8])
    data = SimpleNamespace(qpos=np.zeros(16), qvel=np.zeros(14))
    data.qpos[[3, 11]] = [0.9, 0.42]
    data.qpos[[4, 12]] = 1
    # Fast arm and hinge velocities are outside the reset object test.
    data.qvel[[0, 7]] = 25.0
    sampled = data.qpos.copy()
    sampled[[3, 11]] += 0.075
    return SimpleNamespace(model=model, data=data), sampled


@pytest.mark.parametrize(
    "field, index, amount, key",
    [
        ("qpos", 3, -3, "max_travel_m"),
        ("qpos", 10, 0.25, "max_travel_m"),
        ("qvel", 9, 0.4, "max_speed_m_s"),
        ("qvel", 4, -13, "max_angular_rad_s"),
    ],
)
def test_reject_ejected_or_still_moving_free_body(field, index, amount, key):
    sim, sampled = _scene()
    assert settling_failure(sim, sampled) is None
    getattr(sim.data, field)[index] += amount
    failure = settling_failure(sim, sampled)
    assert failure[key] >= abs(amount)
    getattr(sim.data, field)[index] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        settling_failure(sim, sampled)


def test_check_uses_3d_speed_and_does_not_change_state():
    sim, sampled = _scene()
    sim.data.qvel[8:11] = 0.16
    before = sim.data.qvel.copy()
    assert settling_failure(sim, sampled)["max_speed_m_s"] == pytest.approx(np.sqrt(3) * 0.16)
    assert np.array_equal(before, sim.data.qvel)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("none", None),
        ("jump", "uncommanded_ejection"),
        ("clock", "solver_reset"),
        ("nan", "solver_reset"),
    ],
)
def test_detached_probe_catches_transient_ejection_and_clock_reset(monkeypatch, fault, reason):
    model = SimpleNamespace(
        jnt_type=np.array([3, 0]), jnt_qposadr=np.array([0, 1]), opt=SimpleNamespace(timestep=0.002)
    )
    fields = ("qpos", "qvel", "act", "ctrl", "qacc_warmstart", "mocap_pos", "mocap_quat")

    def make_data(model):
        return SimpleNamespace(time=0.0, **{field: np.zeros(8) for field in fields})

    live = make_data(model)
    live.time = 0.5
    live.ctrl[0] = 0.73
    live.qpos[3] = 0.9
    sim = SimpleNamespace(model=SimpleNamespace(_model=model), data=live)
    calls = []

    def step(m, d):
        assert m is model and d is not live and d.ctrl[0] == 0.73
        calls.append(d.time)
        d.time += 0.002
        d.qpos[0] += 1.0  # The hinge is not a free object.
        d.qpos[3] = 0.9
        if len(calls) == 16:
            if fault == "clock":
                d.time = 0
            elif fault == "jump":
                d.qpos[3] += 0.31
            elif fault == "nan":
                d.qpos[3] = np.nan

    monkeypatch.setattr(passive, "import_module", lambda _: SimpleNamespace(MjData=make_data, mj_step=step))
    result = passive.first_interval_failure(sim)
    assert live.time == 0.5 and live.qpos[0] == 0 and live.qpos[3] == 0.9
    if reason:
        assert result["reason"] == reason and result["probe_step"] == 16
        assert len(calls) == 16
    else:
        assert result is None and len(calls) == 25
