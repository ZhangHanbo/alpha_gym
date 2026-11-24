"""CPU command-contract tests; no Isaac engine or rendered-frame claims."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.simulations.isaac.physx_scene import PhysxScene


@pytest.fixture
def scene(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "isaacsim.core.utils.types", SimpleNamespace(ArticulationAction=SimpleNamespace)
    )
    runtime = object.__new__(PhysxScene)
    runtime.kinematics = [
        SimpleNamespace(lower=np.full(7, -2), upper=np.full(7, 2), velocity=np.ones(7)) for _ in range(2)
    ]
    commands = [[], []]
    runtime.robots = [SimpleNamespace(apply_action=commands[arm].append) for arm in range(2)]
    runtime.indices = [np.arange(9), np.arange(9)]
    state = {"physics_step": 0, "arm_qpos": np.zeros((2, 7)), "gripper_width_m": np.array([0.02, 0.03])}

    def step(**_):
        assert all(len(values) == state["physics_step"] + 1 for values in commands)
        state["physics_step"] += 1

    runtime.world = SimpleNamespace(step=step)
    runtime.timeline = SimpleNamespace(play=lambda: None, commit=lambda: None)
    runtime.snapshot = lambda: dict(state)
    return runtime, commands


def test_joint_reference_uses_drives_with_atomic_substeps_and_preserves_input(scene):
    runtime, commands = scene
    target = np.ones((2, 7))
    widths = np.array([0.04, 0.06])
    after, reports, actual = runtime.execute_joint_targets(target, widths)
    assert after["physics_step"] == 12 and all(r["valid"] for r in reports)
    np.testing.assert_array_equal(target, np.ones((2, 7)))
    np.testing.assert_array_equal(widths, [0.04, 0.06])
    np.testing.assert_allclose(actual, 0.82 / 20)
    for arm in range(2):
        assert len(commands[arm]) == 12
        np.testing.assert_allclose(commands[arm][-1].joint_positions[:7], actual[arm])
        np.testing.assert_allclose(commands[arm][-1].joint_positions[7:], widths[arm] / 2)
        assert np.all(np.diff([c.joint_positions[0] for c in commands[arm]]) > 0)


def test_invalid_one_arm_holds_both_arms_and_jaws(scene):
    runtime, commands = scene
    target = np.ones((2, 7))
    target[1, 0] = 3
    _, reports, actual = runtime.execute_joint_targets(target, [0.08, 0.08])
    assert reports[0]["valid"] and not reports[1]["valid"]
    np.testing.assert_array_equal(actual, np.zeros((2, 7)))
    for arm, expected in enumerate([0.01, 0.015]):
        for command in commands[arm]:
            np.testing.assert_array_equal(command.joint_positions[:7], np.zeros(7))
            np.testing.assert_allclose(command.joint_positions[7:], expected)


@pytest.mark.parametrize(
    "targets,widths",
    [(np.zeros((2, 8)), [0, 0]), (np.full((2, 7), np.nan), [0, 0]), (np.zeros((2, 7)), [0, np.nan])],
)
def test_malformed_commands_do_not_advance_physics(scene, targets, widths):
    runtime, commands = scene
    with pytest.raises(ValueError):
        runtime.execute_joint_targets(targets, widths)
    assert runtime.snapshot()["physics_step"] == 0
    assert commands == [[], []]
