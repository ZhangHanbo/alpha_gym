"""Regressions for the falsy-zero bug in success predicates.

A projected value of exactly 0.0 (closed door, perfect placement) is a REAL
measurement and must be evaluated — never treated as missing and silently
replaced by the env's native success flag.
"""

from alpha_gym.benchmarks import success_registry as sr


def test_door_qpos_zero_is_a_measurement_not_missing():
    # door closed (qpos=0.0) but env claims success — predicate must say False
    assert sr.evaluate(
        "door_open_threshold", {}, {"door_qpos": 0.0, "success": True},
        {"door_qpos_threshold": 0.5},
    ) is False


def test_drawer_qpos_zero():
    assert sr.evaluate(
        "drawer_qpos_above_threshold", {}, {"drawer_qpos": 0.0, "success": True},
        {"drawer_qpos_threshold": 0.3},
    ) is False


def test_object_dist_zero_is_perfect_placement():
    assert sr.evaluate(
        "object_in_target_zone", {}, {"object_to_target_dist": 0.0, "success": False},
        {"distance_threshold_m": 0.05},
    ) is True


def test_peg_dist_zero_is_inserted():
    assert sr.evaluate(
        "peg_inserted", {}, {"peg_z_in_hole": 0.0, "success": False},
        {"z_threshold_m": 0.02, "max_force_N": 50.0},
    ) is True


def test_peg_force_read_from_info():
    # projection writes max_contact_force_N into info; over-limit force fails
    assert sr.evaluate(
        "peg_inserted", {},
        {"peg_z_in_hole": 0.0, "max_contact_force_N": 100.0},
        {"z_threshold_m": 0.02, "max_force_N": 50.0},
    ) is False


def test_rot_error_zero_is_success():
    assert sr.evaluate(
        "cube_rotated_to_target_within_tol", {},
        {"rot_error_rad": 0.0, "success": False},
        {"angle_tol_rad": 0.087},
    ) is True


def test_fallback_still_engages_when_key_truly_missing():
    assert sr.evaluate(
        "door_open_threshold", {}, {"success": True}, {"door_qpos_threshold": 0.5}
    ) is True


def test_native_success_predicate():
    assert sr.evaluate("native_success", {}, {"success": True}, {}) is True
    assert sr.evaluate("native_success", {}, {"success": False}, {}) is False
    assert sr.evaluate("native_success", {}, {}, {}) is False
