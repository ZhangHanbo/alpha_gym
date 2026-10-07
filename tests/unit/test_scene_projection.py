"""Declarative projection evaluator against a fake backend (no sim)."""

import numpy as np
import pytest

from alpha_gym.scenes.projection import StateUnavailableError, evaluate
from alpha_gym.scenes.spec import ProjectionBinding, yaw_to_quat_wxyz


class _FakeBackend:
    def __init__(self):
        self.poses = {
            "cube": np.array([0.1, 0.2, 0.02, 1, 0, 0, 0], dtype=float),
            "goal": np.array([0.1, 0.2, 0.30, *yaw_to_quat_wxyz(np.pi / 2)], dtype=float),
        }
        self.joints = {("cab", "j0"): (0.3, 0.0, 1.2)}  # (q, lo, hi)

    def get_entity_pose(self, name):
        return self.poses[name]

    def get_joint_qpos(self, name, joint=None):
        q, _, _ = self.joints[(name, joint or "j0")]
        return q

    def get_joint_open_frac(self, name, joint=None):
        q, lo, hi = self.joints[(name, joint or "j0")]
        return (q - lo) / (hi - lo)


def test_all_binding_forms():
    out = evaluate(
        {
            "cube_pose": ProjectionBinding(entity="cube", attr="pos"),
            "target_xy": ProjectionBinding(entity="goal", attr="pos.xy"),
            "cube_z": ProjectionBinding(entity="cube", attr="pos.z"),
            "goal_pose7": ProjectionBinding(entity="goal", attr="pose"),
            "door_qpos": ProjectionBinding(entity="cab", attr="joint_qpos", joint="j0"),
            "door_open_frac": ProjectionBinding(entity="cab", attr="joint_open_frac", joint="j0"),
            "object_to_target_dist": ProjectionBinding(distance=["cube", "goal"]),
            "rot_error_rad": ProjectionBinding(rot_error=["cube", "goal"]),
        },
        _FakeBackend(),
    )

    np.testing.assert_allclose(out["cube_pose"], [0.1, 0.2, 0.02])
    np.testing.assert_allclose(out["target_xy"], [0.1, 0.2])
    assert out["cube_z"] == 0.02
    assert out["goal_pose7"].shape == (7,)
    assert out["door_qpos"] == 0.3
    assert out["door_open_frac"] == 0.25
    assert abs(out["object_to_target_dist"] - 0.28) < 1e-9
    assert abs(out["rot_error_rad"] - np.pi / 2) < 1e-9


def test_partial_projection_must_be_explicit():
    out = evaluate(
        {
            "good": ProjectionBinding(entity="cube", attr="pos"),
            "bad": ProjectionBinding(entity="ghost", attr="pos"),
        },
        _FakeBackend(),
        allow_partial=True,
    )
    assert "good" in out and "bad" not in out


def test_failed_binding_is_strict_by_default():
    with pytest.raises(StateUnavailableError):
        evaluate(
            {"bad": ProjectionBinding(entity="ghost", attr="pos")},
            _FakeBackend(),
        )


def test_empty_bindings():
    assert evaluate({}, _FakeBackend()) == {}
    assert evaluate(None, _FakeBackend()) == {}
