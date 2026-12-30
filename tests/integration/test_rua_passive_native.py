"""Isolated LIBERO-Pro probes for admitted passive drops and control clocks."""

import os

import numpy as np
import pytest

from alpha_gym.data_engine.cases import validate
from alpha_gym.data_engine.execution.host import open_case
from alpha_gym.data_engine.privileged import libero, passive
from alpha_gym.data_engine.privileged.state import state
from alpha_gym.data_engine.rua.pilot import pilot
from alpha_gym.data_engine.tasks.manifest import _record

pytestmark = pytest.mark.skipif(
    os.getenv("ALPHA_GYM_TEST_LIBERO_PRO") != "1", reason="Requires the pinned Pro runtime"
)
REF = "libero_pro/libero_10_lan/0"


@pytest.mark.parametrize("task", [REF, "libero_pro/libero_object_lan/0"])
def test_vertical_drop_copy_never_moves_live_body_or_advances_clock(task):
    row = _record(task, 3, "train")
    with open_case(validate(row)) as env:
        raw, info = env.reset()
        sim = libero._sim(env)
        before = state(env)
        proof = libero.audit(env)
        after = state(env)
        assert proof["safe"] and "unstable_reset" not in proof
        assert before["time"] == after["time"]
        for key in ("qpos", "qvel", "act", "ctrl", "qacc_warmstart"):
            assert np.array_equal(before[key], after[key])
        if "passive_drop" in proof:
            measured = proof["passive_drop"]
            assert not passive.confirmed(measured, before)
            for tick in range(1, passive.HOLD_STEPS + 1):
                _, _, term, trunc, info = env.step(np.r_[np.zeros(6), -1.0])
                assert not term and not trunc and info["control_step"] == tick
                if tick >= passive.HOLD_STEPS - 1:
                    assert passive.confirmed(measured, state(env))
        else:
            # Some pinned platform builds have already settled the groceries.
            assert libero.settling_failure(sim, env._backend.sampled_initial_qpos) is None


@pytest.mark.parametrize("task", [REF, "libero_pro/libero_object_lan/0"])
def test_native_pilot_replays_expert_and_verifies_public_hold(tmp_path, task):
    report = pilot(task, tmp_path, ordinal=3)
    assert report["teacher"]["replayed"] and report["teacher"]["success"]
    assert set(report["paired"]) == {"benchmark_rgb", "robot_rgbd"}
    assert all(branch["steps"] > passive.HOLD_STEPS for branch in report["public"].values())
    assert not list(tmp_path.iterdir())
