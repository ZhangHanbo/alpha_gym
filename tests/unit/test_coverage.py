"""Contract tests for alpha_gym.data_engine.observed.coverage.summarize."""

import unittest

from alpha_gym.data_engine.observed.coverage import summarize

SCENES = (1, 2, 3)
PROFILES = ("robot_rgbd", "benchmark_rgb")
SEMANTIC = ("image_reference", "tool_value")
CONDITIONS = ("clear", "withheld", *SEMANTIC, "missing_receipt")
ARMS = ("structure", "replay")


def _arms(structure=0, replay=0):
    return {"structure": structure, "replay": replay}


def _row(scene=1, profile="robot_rgbd", condition="clear", arm="structure", repeat=0, outcome="accept"):
    return {
        "scene": scene,
        "profile": profile,
        "condition": condition,
        "arm": arm,
        "repeat": repeat,
        "outcome": outcome,
    }


def _full_rows():
    rows = []
    for scene in SCENES:
        for profile in PROFILES:
            for condition in CONDITIONS:
                for arm in ARMS:
                    for repeat in (0, 1):
                        valid = condition in ("clear", "withheld")
                        missing = condition == "missing_receipt"
                        outcome = "accept" if valid or (not missing and arm == "structure") else "reject"
                        rows.append(_row(scene, profile, condition, arm, repeat, outcome))
    return rows


def _put(rows, outcome, repeat=None, **match):
    hits = 0
    for row in rows:
        if (repeat is None or row["repeat"] == repeat) and all(row.get(k) == v for k, v in match.items()):
            row["outcome"], hits = outcome, hits + 1
    assert hits, match


class TestSummarize(unittest.TestCase):
    def test_empty_and_complete_results(self):
        self.assertEqual(
            summarize([]),
            {
                "expected": 120,
                "observed": 0,
                "missing": 120,
                "errors": 0,
                "unstable": 0,
                "false_rejects": _arms(),
                "false_accepts": _arms(),
                "control_misses": _arms(),
                "improved_scenes": [],
                "passed": False,
            },
        )
        rows = _full_rows()
        self.assertEqual(len(rows), 120)
        self.assertEqual(
            summarize(rows),
            {
                "expected": 120,
                "observed": 120,
                "missing": 0,
                "errors": 0,
                "unstable": 0,
                "false_rejects": _arms(),
                "false_accepts": _arms(24, 0),
                "control_misses": _arms(),
                "improved_scenes": [1, 2, 3],
                "passed": True,
            },
        )

    def test_partial_counts_separate_missing_errors_and_rejections(self):
        rows = [
            _row(outcome="error"),
            _row(repeat=1),
            _row(arm="replay", outcome="reject"),
            _row(arm="replay", repeat=1, outcome="reject"),
            _row(condition="withheld", outcome="reject"),
            _row(condition="withheld", repeat=1),
            _row(condition="image_reference"),
            _row(condition="image_reference", repeat=1),
            _row(condition="image_reference", arm="replay", outcome="error"),
            _row(condition="image_reference", arm="replay", repeat=1, outcome="error"),
            _row(condition="tool_value", arm="replay", outcome="accept"),
            _row(condition="tool_value", arm="replay", repeat=1, outcome="reject"),
            _row(condition="missing_receipt", outcome="accept"),
            _row(condition="missing_receipt", repeat=1, outcome="accept"),
            _row(condition="missing_receipt", arm="replay", outcome="accept"),
            _row(condition="missing_receipt", arm="replay", repeat=1, outcome="reject"),
            _row(profile="benchmark_rgb", condition="image_reference"),
        ]
        self.assertEqual(
            summarize(rows),
            {
                "expected": 120,
                "observed": 17,
                "missing": 103,
                "errors": 3,
                "unstable": 4,
                "false_rejects": _arms(1, 2),
                "false_accepts": _arms(5, 2),
                "control_misses": _arms(2, 1),
                "improved_scenes": [],
                "passed": False,
            },
        )

    def test_improved_scenes_require_same_profile_fault_and_both_repeats(self):
        rows = [
            _row(3, "benchmark_rgb", "tool_value", "structure", 0),
            _row(3, "benchmark_rgb", "tool_value", "structure", 1),
            _row(3, "benchmark_rgb", "tool_value", "replay", 0, "reject"),
            _row(3, "benchmark_rgb", "tool_value", "replay", 1, "reject"),
            _row(1, "robot_rgbd", "image_reference", "structure", 0),
            _row(1, "robot_rgbd", "image_reference", "structure", 1),
            _row(1, "robot_rgbd", "image_reference", "replay", 0, "reject"),
            _row(1, "robot_rgbd", "image_reference", "replay", 1, "reject"),
            _row(2, "robot_rgbd", "image_reference", "structure", 0),
            _row(2, "robot_rgbd", "image_reference", "structure", 1),
            _row(2, "robot_rgbd", "image_reference", "replay", 0),
            _row(2, "robot_rgbd", "image_reference", "replay", 1, "reject"),
            _row(2, "robot_rgbd", "tool_value", "replay", 0, "reject"),
            _row(2, "robot_rgbd", "tool_value", "replay", 1, "reject"),
            _row(2, "benchmark_rgb", "image_reference", "structure", 0),
            _row(2, "benchmark_rgb", "image_reference", "structure", 1),
        ]
        result = summarize(rows)
        self.assertEqual(result["improved_scenes"], [1, 3])
        self.assertEqual(result["unstable"], 1)
        self.assertEqual(result["false_accepts"], _arms(8, 1))
        self.assertEqual(result["observed"], 16)
        self.assertFalse(result["passed"])

    def test_passed_fails_when_any_gate_fails(self):
        cases = []
        rows = _full_rows()
        rows.pop()
        cases.append(rows)
        rows = _full_rows()
        _put(rows, "error", scene=1, profile="robot_rgbd", condition="clear", arm="structure")
        cases.append(rows)
        rows = _full_rows()
        _put(
            rows,
            "reject",
            repeat=0,
            scene=1,
            profile="robot_rgbd",
            condition="image_reference",
            arm="structure",
        )
        cases.append(rows)
        rows = _full_rows()
        _put(rows, "reject", scene=1, profile="robot_rgbd", condition="clear", arm="structure")
        cases.append(rows)
        rows = _full_rows()
        _put(rows, "reject", scene=1, profile="robot_rgbd", condition="withheld", arm="replay")
        cases.append(rows)
        rows = _full_rows()
        _put(rows, "accept", scene=1, profile="robot_rgbd", condition="missing_receipt", arm="structure")
        cases.append(rows)
        rows = _full_rows()
        _put(rows, "accept", scene=1, profile="robot_rgbd", condition="image_reference", arm="replay")
        cases.append(rows)
        rows = _full_rows()
        for profile in PROFILES:
            for condition in SEMANTIC:
                _put(rows, "reject", scene=1, profile=profile, condition=condition, arm="structure")
        cases.append(rows)
        for index, rows in enumerate(cases):
            with self.subTest(case=index):
                self.assertFalse(summarize(rows)["passed"])

    def test_duplicate_and_invalid_rows_raise_value_error(self):
        base = _row()
        with self.assertRaises(ValueError):
            summarize([base, {**base, "outcome": "reject"}])
        missing = dict(base)
        missing.pop("arm")
        invalid = [
            "not-a-dict",
            {**base, "extra": 0},
            missing,
            {**base, "scene": True},
            {**base, "scene": 1.0},
            {**base, "scene": 4},
            {**base, "repeat": False},
            {**base, "repeat": 2},
            {**base, "profile": "other"},
            {**base, "condition": "invalid"},
            {**base, "arm": "other"},
            {**base, "outcome": "other"},
        ]
        for row in invalid:
            with self.subTest(row=row), self.assertRaises(ValueError):
                summarize([row])
        with self.assertRaises(ValueError):
            summarize((base,))

    def test_input_is_not_mutated(self):
        rows = _full_rows()
        before = [dict(row) for row in rows]
        summarize(rows)
        self.assertEqual(rows, before)


if __name__ == "__main__":
    unittest.main()
