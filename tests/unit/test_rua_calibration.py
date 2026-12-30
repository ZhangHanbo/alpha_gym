"""Calibration must match the sensor clock and stay on the training side."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters.groceries import HOLD_STEPS, trajectory
from alpha_gym.data_engine.rua.dataset import file_hash
from alpha_gym.data_engine.tasks.manifest import _record
from alpha_gym.data_engine.util import digest, write
from tools.rua import collect_pilots as pilots
from tools.rua.fit_grocery_rgb import _read

REF = "libero_pro/libero_10_object/0"


def _step(actions, *, offset=0, done=False):
    def step(action):
        actions.append(action)
        t = len(actions)
        return t, 0, done, False, dict(control_step=t + offset, success=False)

    return SimpleNamespace(step=step)


def test_wait_for_two_stationary_measurements(monkeypatch):
    actions = []
    checked = []
    monkeypatch.setattr(pilots, "state", lambda env, info: info["control_step"])
    monkeypatch.setattr(pilots, "confirmed", lambda plan, t: checked.append((plan, t)) or True)
    image, _ = pilots._settled_view(_step(actions), {"passive_drop": "drop"})
    assert image == len(actions) == HOLD_STEPS
    assert checked == [("drop", HOLD_STEPS - 1), ("drop", HOLD_STEPS)]
    assert all(np.array_equal(action, [0, 0, 0, 0, 0, 0, -1]) for action in actions)
    monkeypatch.setattr(pilots, "confirmed", lambda plan, t: t != HOLD_STEPS)
    with pytest.raises(ValueError, match="Unconfirmed"):
        pilots._settled_view(_step([]), {"passive_drop": "drop"})


def test_no_calibration_on_invalid_reset_or_clock():
    actions = []
    with pytest.raises(ValueError, match="Unstable"):
        pilots._settled_view(_step(actions), dict(unstable_reset=True))
    assert not actions
    for env in [_step([], offset=1), _step([], done=True)]:
        with pytest.raises(ValueError, match="Unexpected"):
            pilots._settled_view(env, {})


def test_settled_only_reads_intact_first_training_pilot_at_detection_time(tmp_path):
    path = tmp_path / "observation.npz"
    np.savez(path, rgb=np.zeros((4, 4, 3), dtype=np.uint8))
    audit = dict(cross_edition_checked=True, safe=True)
    data = dict(
        schema=pilots.SETTLED,
        observation_step=HOLD_STEPS,
        audit=audit,
        row=_record(REF, 0, "train"),
        observation=file_hash(path),
    )

    def seal(**updates):
        item = dict(data, **updates)
        write(tmp_path / "private.json", dict(item, sha256=digest(item)))

    seal()
    assert _read(tmp_path, REF, settled=True)[1]["rgb"].shape == (4, 4, 3)
    with pytest.raises(ValueError):
        _read(tmp_path, REF)
    for changes in (
        dict(schema=pilots.VERSION),
        dict(observation_step=HOLD_STEPS - 1),
        dict(audit=dict(audit, cross_edition_checked=False)),
        dict(audit=dict(audit, unstable_reset=True)),
        dict(row=_record(REF, 1, "train")),
    ):
        seal(**changes)
        with pytest.raises(ValueError):
            _read(tmp_path, REF, settled=True)
    with pytest.raises(ValueError):
        _read(tmp_path, REF, 1, settled=True)
    seal()
    path.write_bytes(b"mutated")
    with pytest.raises(ValueError):
        _read(tmp_path, REF, settled=True)


@pytest.mark.parametrize("item", ["milk", "orange juice"])
def test_peak_carton_height_is_specific_to_low_table(item):
    def grip(z):
        q, stages = trajectory(
            item, dict(position=[0.03, -0.12, z]), dict(position=[-0.02, 0.25, z], height_m=0.14)
        )
        return next(point[2] for phase, point, *_ in stages if phase == "descend") - z

    assert np.isclose(grip(0.002), 0.120)
    assert grip(0.43) < 0.115


@pytest.mark.parametrize(
    "item, dx, dy, tray, tilted",
    [
        ("butter", -0.048, 0.178, False, True),
        ("butter", -0.048, 0.178, True, False),
        ("butter", -0.048, 0.23, False, False),
        ("butter", 0.20, 0.178, False, False),
        ("butter", 0.04, -0.17, False, False),
        ("cream cheese", -0.048, 0.178, False, False),
    ],
)
def test_flat_packet_approach_keeps_the_release_offset(item, dx, dy, tray, tilted):
    source = np.array([0.050, 0.075, 0.43])
    goal = source + [dx, dy, 0.0]
    q, steps = trajectory(
        item,
        dict(position=source.tolist()),
        dict(position=goal.tolist(), height_m=0.06 if tray else 0.14),
        tray=tray,
    )
    assert np.isclose(np.linalg.norm(q), 1)
    assert (q[0] < 0) == tilted
    points = {name: point for name, point, *_ in steps}
    assert np.allclose(points["lower"][:2] - points["descend"][:2], [dx, dy])
    assert np.isclose(points["descend"][1], source[1] - (0.003 if tilted else 0))
