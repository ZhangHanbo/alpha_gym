import math
import unittest

from alpha_gym.data_engine.observed.monitor import inspect_motion

PHASES = ("approach", "descend", "pinch", "lift", "transport", "lower", "release", "retreat")
BASE = {"distance_m": 0.003, "angle_rad": 0.02, "gripper_width_m": 0.03}


def sample(**updates):
    data = BASE.copy()
    data.update(updates)
    return data


class TestInspectMotion(unittest.TestCase):
    def test_allowed_phases_return_within_tolerance(self):
        for phase in PHASES:
            with self.subTest(phase=phase):
                self.assertEqual(inspect_motion(phase, sample()), "within_tolerance")

    def test_zero_integer_measurements_are_accepted(self):
        data = {"distance_m": 0, "angle_rad": 0, "gripper_width_m": 0}
        self.assertEqual(inspect_motion("approach", data), "within_tolerance")

    def test_pose_thresholds_are_inclusive(self):
        self.assertEqual(inspect_motion("approach", sample(distance_m=0.007)), "within_tolerance")
        self.assertEqual(inspect_motion("approach", sample(angle_rad=0.065)), "within_tolerance")
        self.assertEqual(inspect_motion("approach", sample(distance_m=0.0070001)), "pose_deviation")
        self.assertEqual(inspect_motion("approach", sample(angle_rad=0.0650001)), "pose_deviation")

    def test_pose_deviation_precedes_grasp_uncertain(self):
        for phase in ("lift", "transport"):
            for data in (
                sample(distance_m=0.008, gripper_width_m=0.1),
                sample(angle_rad=0.07, gripper_width_m=0.1),
            ):
                with self.subTest(phase=phase, data=data):
                    self.assertEqual(inspect_motion(phase, data), "pose_deviation")

    def test_gripper_bounds_are_inclusive_for_grasp_phases(self):
        for phase in ("lift", "transport"):
            for width in (0.002, 0.068):
                with self.subTest(phase=phase, width=width):
                    self.assertEqual(inspect_motion(phase, sample(gripper_width_m=width)), "within_tolerance")
            for width in (0.001999, 0.068001):
                with self.subTest(phase=phase, width=width):
                    self.assertEqual(inspect_motion(phase, sample(gripper_width_m=width)), "grasp_uncertain")

    def test_gripper_bounds_do_not_apply_to_other_phases(self):
        for phase in ("approach", "descend", "pinch", "lower", "release", "retreat"):
            with self.subTest(phase=phase):
                self.assertEqual(inspect_motion(phase, sample(gripper_width_m=0.1)), "within_tolerance")

    def test_malformed_values_raise_value_error(self):
        bad_values = (math.nan, math.inf, -math.inf, -0.001, False, True, "0.1", None)
        for key in BASE:
            for value in bad_values:
                with self.subTest(key=key, value=value):
                    self.assertRaises(ValueError, inspect_motion, "approach", sample(**{key: value}))

    def test_unknown_phase_raises_value_error(self):
        for phase in ("", "APPROACH", "unknown", "approach "):
            with self.subTest(phase=phase):
                self.assertRaises(ValueError, inspect_motion, phase, sample())

    def test_measurement_keys_must_be_exact(self):
        for key in BASE:
            data = sample()
            del data[key]
            with self.subTest(missing=key):
                self.assertRaises(ValueError, inspect_motion, "approach", data)
        with self.subTest(extra="extra"):
            self.assertRaises(ValueError, inspect_motion, "approach", sample(extra=1))

    def test_measurements_must_be_a_dict(self):
        for data in (None, [], "bad"):
            with self.subTest(data=data):
                self.assertRaises(ValueError, inspect_motion, "approach", data)
