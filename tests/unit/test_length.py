import math
import unittest

from alpha_gym.data_engine.observed.scale import compare


class CompareTests(unittest.TestCase):
    def test_column_medians_and_mixed_ratios(self):
        baseline = [
            {"operations": 10, "public_s": 2.0, "expert_s": 12.0, "terminal": True},
            {"operations": 20, "public_s": 4.0, "expert_s": 4.0, "terminal": True},
            {"operations": 40, "public_s": 8.0, "expert_s": 10.0, "terminal": True},
            {"operations": 30, "public_s": 16.0, "expert_s": 2.0, "terminal": True},
        ]
        sample = {"operations": 80, "public_s": 100.0, "expert_s": 65.0, "terminal": True}
        self.assertEqual(
            compare(baseline, sample),
            {
                "ratios": {"operations": 80 / 25, "public_s": 100 / 6, "expert_s": 65 / 7},
                "qualified": False,
                "n": 4,
            },
        )

    def test_threshold_is_inclusive_and_applies_to_every_column(self):
        baseline = [{"operations": 10, "public_s": 2.0, "expert_s": 4.0, "terminal": True}] * 4
        sample = {"operations": 100, "public_s": 20.0, "expert_s": 40.0, "terminal": True}
        self.assertEqual(
            compare(baseline, sample),
            {
                "ratios": {"operations": 10.0, "public_s": 10.0, "expert_s": 10.0},
                "qualified": True,
                "n": 4,
            },
        )
        self.assertFalse(compare(baseline, {**sample, "public_s": 18.0})["qualified"])

    def test_fewer_than_four_pairs_never_qualify(self):
        sample = {"operations": 10000, "public_s": 1e7, "expert_s": 1e7, "terminal": True}
        for n in (1, 2, 3):
            with self.subTest(n=n):
                baseline = [{"operations": 10, "public_s": 1.0, "expert_s": 1.0, "terminal": True}] * n
                result = compare(baseline, sample)
                self.assertEqual(result["n"], n)
                self.assertEqual(
                    result["ratios"],
                    {
                        "operations": 1000.0,
                        "public_s": 1e7,
                        "expert_s": 1e7,
                    },
                )
                self.assertFalse(result["qualified"])

    def test_strict_bool_and_successful_baseline_validation(self):
        baseline = [{"operations": 10, "public_s": 1.0, "expert_s": 1.0, "terminal": True}] * 4
        sample = {"operations": 100, "public_s": 10.0, "expert_s": 10.0, "terminal": True}
        self.assertFalse(compare(baseline, {**sample, "terminal": False})["qualified"])
        bad_cases = []
        for field in ("operations", "public_s", "expert_s"):
            bad_cases.append((baseline, {**sample, field: True}))
            bad_cases.append(([{**baseline[0], field: True}, *baseline[1:]], sample))
        for terminal in (0, 1):
            bad_cases.append((baseline, {**sample, "terminal": terminal}))
            bad_cases.append(([{**baseline[0], "terminal": terminal}, *baseline[1:]], sample))
        bad_cases.append(([{**baseline[0], "terminal": False}, *baseline[1:]], sample))
        for rows, data in bad_cases:
            with self.assertRaises(ValueError):
                compare(rows, data)

    def test_nonfinite_underflow_overflow_and_bounds_are_rejected(self):
        baseline = [{"operations": 10, "public_s": 1.0, "expert_s": 1.0, "terminal": True}] * 4
        sample = {"operations": 100, "public_s": 10.0, "expert_s": 10.0, "terminal": True}
        for value in (math.nan, math.inf, -math.inf):
            for field in ("public_s", "expert_s"):
                with self.subTest(field=field, value=value, where="sample"):
                    with self.assertRaises(ValueError):
                        compare(baseline, {**sample, field: value})
                with self.subTest(field=field, value=value, where="baseline"):
                    with self.assertRaises(ValueError):
                        compare([{**baseline[0], field: value}, *baseline[1:]], sample)
        tiny_base = [{"operations": 10, "public_s": 1e-308, "expert_s": 1.0, "terminal": True}] * 4
        high_base = [{"operations": 10, "public_s": 1e7, "expert_s": 1.0, "terminal": True}] * 4
        with self.assertRaises(ValueError):
            compare(tiny_base, {**sample, "public_s": 1e7})
        with self.assertRaises(ValueError):
            compare(high_base, {**sample, "public_s": 5e-324})
        for field, value in (
            ("operations", 10001),
            ("operations", 10.0),
            ("public_s", 10000001.0),
            ("expert_s", 0.0),
        ):
            with self.assertRaises(ValueError):
                compare(baseline, {**sample, field: value})


if __name__ == "__main__":
    unittest.main()
