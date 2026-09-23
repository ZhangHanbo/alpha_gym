"""RuntimeV2 registration and legacy-facade contract checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from alpha_gym.benchmarks import get
from alpha_gym.simulations.runtime_v2 import (
    ActionCommand,
    AmbiguousRobotError,
    CameraFrame,
    EntityState,
    RobotState,
    RuntimeV2SimBackendFacade,
    StepResult,
)


@dataclass
class _Runtime:
    robot_names = ("left", "right")
    entity_names = ("cube",)

    def reset(self, *, seed: int | None = None, options=None):
        return {"seed": seed}

    def step(self, command):
        return StepResult({"contract": command.contract}, 1.0, False, False, {})

    def robot_state(self, name):
        return RobotState(name, np.ones(2), np.zeros(2), np.zeros(7), 0.08)

    def entity_state(self, name):
        return EntityState(name, np.asarray([0, 0, 0, 1, 0, 0, 0]), np.zeros(3), np.zeros(3))

    def contacts(self):
        return ()

    def render(self, camera):
        return CameraFrame(camera, np.zeros((2, 3, 3), np.uint8), None, np.eye(3), np.eye(4), 0, 0)

    def close(self):
        pass

    def get_state(self):
        return {"ok": True}

    def set_state(self, state):
        assert state["ok"] is True


def _adapter(values):
    return ActionCommand(values, "test", "world")


def test_dual_franka_registered_as_runtime_v2():
    spec = get("object_centric.causal_dual_franka_v1")
    assert spec.metadata["runtime_api"] == "v2"
    assert spec.implementation_status == "implemented"


def test_facade_requires_explicit_primary_robot_for_legacy_accessor():
    facade = RuntimeV2SimBackendFacade(_Runtime(), action_adapter=_adapter, embodiment=object())
    with pytest.raises(AmbiguousRobotError):
        facade.get_robot_qpos()
    np.testing.assert_allclose(facade.get_robot_qpos_named("right"), 1.0)


def test_facade_adapts_step_and_render_without_guessing_contract():
    facade = RuntimeV2SimBackendFacade(
        _Runtime(), action_adapter=_adapter, embodiment=object(), primary_robot="left"
    )
    observation, reward, terminated, truncated, _ = facade.step(np.asarray([2.0]))
    assert observation == {"contract": "test"}
    assert (reward, terminated, truncated) == (1.0, False, False)
    assert facade.render().shape == (2, 3, 3)
