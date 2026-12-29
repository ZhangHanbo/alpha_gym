import unittest

from alpha_gym.data_engine.observed.exposure import sensor_fields


class SensorFieldsTests(unittest.TestCase):
    def test_benchmark_output_is_exact_and_lexically_sorted(self):
        fields = ["rgb", "instruction", "proprioception"]
        original = list(fields)
        expected = ("instruction", "proprioception", "rgb")
        self.assertEqual(sensor_fields("benchmark_rgb", fields), expected)
        self.assertEqual(sensor_fields("benchmark_rgb", fields), expected)
        self.assertEqual(fields, original)
        self.assertEqual(
            sensor_fields("benchmark_rgb", ["rgb", "proprioception"]),
            ("proprioception", "rgb"),
        )

    def test_robot_rgbd_accepts_all_permitted_fields_lexically(self):
        fields = [
            "extrinsics",
            "rgb",
            "depth",
            "proprioception",
            "intrinsics",
            "instruction",
        ]
        original = list(fields)
        expected = tuple(sorted(fields))
        self.assertEqual(sensor_fields("robot_rgbd", fields), expected)
        self.assertEqual(sensor_fields("robot_rgbd", fields), expected)
        self.assertEqual(fields, original)

    def test_missing_or_repeated_required_fields_are_rejected(self):
        cases = [
            ("benchmark_rgb", []),
            ("benchmark_rgb", ["rgb"]),
            ("benchmark_rgb", ["proprioception"]),
            ("benchmark_rgb", ["rgb", "proprioception", "rgb"]),
            ("robot_rgbd", ["rgb", "proprioception", "depth", "depth"]),
        ]
        for profile, fields in cases:
            with self.subTest(profile=profile, fields=fields), self.assertRaises(ValueError):
                sensor_fields(profile, fields)

    def test_permission_is_strict_for_each_profile(self):
        cases = [
            ("benchmark_rgb", ["rgb", "proprioception", "depth"]),
            ("benchmark_rgb", ["rgb", "proprioception", "extrinsics"]),
            ("robot_rgbd", ["rgb", "proprioception", "audio"]),
            ("unknown_profile", ["rgb", "proprioception"]),
        ]
        for profile, fields in cases:
            with self.subTest(profile=profile, fields=fields), self.assertRaises(ValueError):
                sensor_fields(profile, fields)

    def test_whitespace_unicode_and_profile_spelling_are_not_normalized(self):
        cases = [
            (" benchmark_rgb", ["rgb", "proprioception"]),
            ("benchmark_rgb", ["rgb", "proprioception", " rgb"]),
            ("benchmark_rgb", ["rgb", "proprioception", "instructi\u00f3n"]),
            ("benchmark_rgb", ["rgb", "proprioception", "instructi\u200bon"]),
            ("robot_rgbd\u200b", ["rgb", "proprioception"]),
        ]
        for profile, fields in cases:
            with self.subTest(profile=profile, fields=fields), self.assertRaises(ValueError):
                sensor_fields(profile, fields)

    def test_invalid_argument_types_raise_value_error(self):
        cases = [
            (None, ["rgb", "proprioception"]),
            (b"benchmark_rgb", ["rgb", "proprioception"]),
            ("benchmark_rgb", ("rgb", "proprioception")),
            ("benchmark_rgb", "rgb,proprioception"),
            ("benchmark_rgb", ["rgb", None, "proprioception"]),
            ("benchmark_rgb", ["rgb", 1, "proprioception"]),
        ]
        for profile, fields in cases:
            with self.subTest(profile=profile, fields=fields), self.assertRaises(ValueError):
                sensor_fields(profile, fields)


if __name__ == "__main__":
    unittest.main()
