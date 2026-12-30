"""Supplemental contact checks preserve native layout refusals as explicit failures."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from alpha_gym.data_engine.tasks.restock import TrainingLayoutError
from alpha_gym.data_engine.util import write
from tools.rua import check_contacts


@pytest.fixture
def rejection(tmp_path):
    path = tmp_path / "rollout-0"
    path.mkdir()
    failure = dict(
        error_type="TrainingLayoutError",
        reason="No room",
        phase="collection",
        before_reset=True,
        profile="robot_rgbd",
        case="trial-1",
    )
    write(path / "failure.json", failure)
    item = dict(
        case="trial-1",
        slot="000000017",
        status="layout_rejected",
        rollout="rollout-0",
        expert=None,
        reset=None,
        steps=0,
        teacher_steps=0,
        accepted=False,
        teacher_success=False,
    )
    return dict(folder=str(tmp_path), profile="robot_rgbd", paired=False, item=item)


def test_native_refusal_kept_without_inventing_an_empty_track(rejection):
    assert check_contacts._rejection(rejection, "No room") == dict(
        slot="000000017",
        profile="robot_rgbd",
        reset=None,
        paired=False,
        public=None,
        expert=None,
        rejection="No room",
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("steps", 1),
        ("teacher_steps", 1),
        ("expert", "expert-0"),
        ("status", "failed"),
        ("reset", "different"),
        ("accepted", True),
        ("teacher_success", True),
    ],
)
def test_refusal_cannot_hide_an_execution(rejection, field, value):
    rejection["item"][field] = value
    with pytest.raises(ValueError, match="Unexpected native"):
        check_contacts._rejection(rejection, "No room")


def test_refusal_must_be_reproduced_with_same_profile_and_reason(rejection):
    with pytest.raises(ValueError, match="rejection changed"):
        check_contacts._rejection(rejection, "Different reason")
    rejection["profile"] = "benchmark_rgb"
    with pytest.raises(ValueError, match="rejection changed"):
        check_contacts._rejection(rejection, "No room")


def test_worker_handles_only_expected_native_layout_error(monkeypatch, rejection):
    from contextlib import nullcontext

    import alpha_gym
    from alpha_gym.data_engine.tasks import bindings, production

    def reset():
        raise TrainingLayoutError("No room")

    env = SimpleNamespace(reset=reset)
    monkeypatch.setattr(production, "production_row", lambda *args: {})
    monkeypatch.setattr(production, "validate_production", lambda row: None)
    monkeypatch.setattr(bindings, "camera_case", lambda *args: None)
    monkeypatch.setattr(bindings, "bind_task", lambda *args, **kwargs: env)
    monkeypatch.setattr(alpha_gym, "make_env", lambda *args: nullcontext(None))
    job = dict(cases=[rejection], slot=17)
    assert check_contacts._worker(job)[0]["rejection"] == "No room"
    rejection["paired"] = True
    with pytest.raises(ValueError, match="Unexpected native"):
        check_contacts._worker(job)

    def broken():
        raise RuntimeError("Simulator unavailable")

    env.reset = broken
    with pytest.raises(RuntimeError, match="Simulator unavailable"):
        check_contacts._worker(job)
