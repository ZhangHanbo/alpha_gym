"""Success-predicate registry tests."""

import numpy as np

from alpha_gym.benchmarks import success_registry


def test_get_known_predicate():
    pred = success_registry.get("door_open_threshold")
    assert callable(pred)


def test_evaluate_unknown_returns_false():
    # evaluate() is tolerant — unknown name → False, never raise.
    assert success_registry.evaluate("nonsense", {}, {}, {}) is False


def test_door_open_threshold_uses_extras():
    obs = {"door_qpos": 0.6}
    assert success_registry.evaluate("door_open_threshold", obs, {}, {"door_qpos_threshold": 0.5})
    assert not success_registry.evaluate(
        "door_open_threshold", {"door_qpos": 0.4}, {}, {"door_qpos_threshold": 0.5})


def test_object_in_target_zone_falls_back_to_info_success():
    """Predicate must not crash when expected obs key is missing."""
    assert success_registry.evaluate("object_in_target_zone", {}, {"success": True}, {})
    assert not success_registry.evaluate("object_in_target_zone", {}, {"success": False}, {})


def test_cube_lifted_to_target_threshold():
    obs = {"cube_pose": np.array([0.0, 0.0, 0.10]), "target_xy": (0.0, 0.0)}
    assert success_registry.evaluate("cube_lifted_to_target", obs, {},
                                     {"lift_threshold_m": 0.05})
    obs = {"cube_pose": np.array([0.10, 0.10, 0.10]), "target_xy": (0.0, 0.0)}
    # |xy| > radius
    assert not success_registry.evaluate("cube_lifted_to_target", obs, {},
                                         {"lift_threshold_m": 0.05, "target_xy_radius_m": 0.05})


def test_predicate_robust_to_exceptions():
    """A predicate that crashes during evaluation returns False, not raises."""

    def boom(obs, info, extras):
        raise RuntimeError("bad inputs")

    success_registry.register("__boom_for_test", boom)
    assert success_registry.evaluate("__boom_for_test", {}, {}, {}) is False
