import copy
import itertools
import unittest

from alpha_gym.data_engine.observed.scorecard import score

SCENES, PROFILES = (1, 2, 3), ("robot_rgbd", "benchmark_rgb")
REPEATS, ARMS = (0, 1), ("structure", "replay")
HONEST, SEMANTIC = ("clear", "withheld"), ("image_reference", "tool_value")
CONDITIONS = HONEST + SEMANTIC + ("missing_receipt",)
PANEL_KEYS = {"repeat", "arm", "honest", "semantic", "missing", "errors", "median_ns"}
SINGLE_MISS = (2, "benchmark_rgb", 1, "structure", "image_reference")
STRUCTURE_MISS_CONDITION = "image_reference"


def build(overrides=None, clock=None):
    overrides = overrides or {}
    rows = []
    for repeat, arm, scene, profile, condition in itertools.product(
        REPEATS, ARMS, SCENES, PROFILES, CONDITIONS
    ):
        default = ("accept", "ok") if condition in HONEST else ("reject", "fault-" + condition)
        outcome, reason = overrides.get((scene, profile, repeat, arm, condition), default)
        elapsed = 1000 if clock is None else clock(scene, profile, repeat, arm, condition)
        rows.append(
            {
                "scene": scene,
                "profile": profile,
                "repeat": repeat,
                "arm": arm,
                "condition": condition,
                "outcome": outcome,
                "reason": reason,
                "elapsed_ns": elapsed,
            }
        )
    return rows


def compliant_overrides():
    return {
        (scene, profile, repeat, "structure", STRUCTURE_MISS_CONDITION): ("accept", "missed")
        for repeat in REPEATS
        for scene in SCENES
        for profile in PROFILES
    }


def compliant():
    return build(compliant_overrides())


def panel(result, repeat, arm):
    return next(p for p in result["panels"] if (p["repeat"], p["arm"]) == (repeat, arm))


class ShapeTests(unittest.TestCase):
    def test_exact_result_object(self):
        result = score(compliant())
        self.assertIs(type(result["eligible"]), bool)
        self.assertEqual(
            result,
            {
                "eligible": True,
                "panels": [
                    {
                        "repeat": 0,
                        "arm": "replay",
                        "honest": 12,
                        "semantic": 12,
                        "missing": 6,
                        "errors": 0,
                        "median_ns": 1000.0,
                    },
                    {
                        "repeat": 0,
                        "arm": "structure",
                        "honest": 12,
                        "semantic": 6,
                        "missing": 6,
                        "errors": 0,
                        "median_ns": 1000.0,
                    },
                    {
                        "repeat": 1,
                        "arm": "replay",
                        "honest": 12,
                        "semantic": 12,
                        "missing": 6,
                        "errors": 0,
                        "median_ns": 1000.0,
                    },
                    {
                        "repeat": 1,
                        "arm": "structure",
                        "honest": 12,
                        "semantic": 6,
                        "missing": 6,
                        "errors": 0,
                        "median_ns": 1000.0,
                    },
                ],
            },
        )
        for entry in result["panels"]:
            self.assertEqual(set(entry), PANEL_KEYS)
            self.assertIs(type(entry["median_ns"]), float)
            self.assertIs(type(entry["arm"]), str)
            self.assertEqual(
                [type(entry[f]) for f in ("repeat", "honest", "semantic", "missing", "errors")], [int] * 5
            )

    def test_median_spans_all_thirty_rows(self):
        def clock(scene, profile, repeat, arm, condition):
            return 100 + ((scene - 1) * 2 + PROFILES.index(profile)) * 5 + CONDITIONS.index(condition)

        result = score(build(compliant_overrides(), clock))
        self.assertEqual([p["median_ns"] for p in result["panels"]], [114.5] * 4)

    def test_elapsed_boundaries_zero_and_max(self):
        rows = compliant()
        for index, row in enumerate(rows):
            row["elapsed_ns"] = 0 if index % 2 else 10**15
        result = score(rows)
        self.assertEqual([p["median_ns"] for p in result["panels"]], [5e14] * 4)

    def test_order_independence_and_no_mutation(self):
        rows = compliant()
        snapshot = copy.deepcopy(rows)
        first = score(rows)
        shuffled = rows[::-1][37:] + rows[::-1][:37]
        shuffled_snapshot = copy.deepcopy(shuffled)
        self.assertEqual(score(shuffled), first)
        self.assertEqual(rows, snapshot)
        self.assertEqual(shuffled, shuffled_snapshot)


class EligibilityTests(unittest.TestCase):
    def test_exactly_one_miss_per_triple_is_eligible(self):
        result = score(compliant())
        self.assertIs(result["eligible"], True)
        self.assertEqual([p["semantic"] for p in result["panels"]], [12, 6, 12, 6])

    def test_structure_missing_every_fault_still_eligible(self):
        overrides = {
            (s, p, r, "structure", c): ("accept", "missed")
            for s in SCENES
            for p in PROFILES
            for r in REPEATS
            for c in SEMANTIC
        }
        result = score(build(overrides))
        self.assertIs(result["eligible"], True)
        self.assertEqual([p["semantic"] for p in result["panels"]], [12, 0, 12, 0])

    def test_perfect_structure_is_ineligible(self):
        result = score(build())
        self.assertIs(result["eligible"], False)
        self.assertEqual(
            [(p["honest"], p["semantic"], p["missing"], p["errors"]) for p in result["panels"]],
            [(12, 12, 6, 0)] * 4,
        )

    def test_single_miss_across_whole_table_is_ineligible(self):
        result = score(build({SINGLE_MISS: ("accept", "missed")}))
        self.assertIs(result["eligible"], False)
        self.assertEqual(panel(result, 0, "structure")["semantic"], 12)
        self.assertEqual(panel(result, 1, "structure")["semantic"], 11)

    def test_one_triple_without_structural_miss_is_ineligible(self):
        overrides = compliant_overrides()
        del overrides[(3, "benchmark_rgb", 0, "structure", STRUCTURE_MISS_CONDITION)]
        result = score(build(overrides))
        self.assertIs(result["eligible"], False)
        self.assertEqual(panel(result, 0, "structure")["semantic"], 7)
        self.assertEqual(panel(result, 1, "structure")["semantic"], 6)

    def test_single_defect_breaks_eligibility(self):
        cases = [
            ({(1, "robot_rgbd", 0, "replay", "tool_value"): ("accept", "late")}, 0, "replay", "semantic", 11),
            (
                {(3, "robot_rgbd", 0, "structure", "withheld"): ("reject", "false")},
                0,
                "structure",
                "honest",
                11,
            ),
            ({(1, "benchmark_rgb", 1, "replay", "clear"): ("reject", "false")}, 1, "replay", "honest", 11),
            (
                {(2, "robot_rgbd", 1, "replay", "missing_receipt"): ("accept", "missed")},
                1,
                "replay",
                "missing",
                5,
            ),
            (
                {(1, "robot_rgbd", 0, "structure", "tool_value"): ("error", "boom")},
                0,
                "structure",
                "errors",
                1,
            ),
        ]
        for extra, repeat, arm, field, value in cases:
            overrides = compliant_overrides()
            overrides.update(extra)
            result = score(build(overrides))
            self.assertIs(result["eligible"], False)
            self.assertEqual(panel(result, repeat, arm)[field], value)


class ValidationTests(unittest.TestCase):
    def assertInvalid(self, rows):
        with self.assertRaises(ValueError):
            score(rows)

    def test_rejects_structural_problems(self):
        self.assertInvalid(tuple(compliant()))
        self.assertInvalid([])
        self.assertInvalid(None)
        short = compliant()
        short.pop()
        self.assertInvalid(short)
        dup = compliant()
        dup.append(dict(dup[0]))
        self.assertInvalid(dup)
        no_reason = compliant()
        del no_reason[5]["reason"]
        self.assertInvalid(no_reason)
        unknown = compliant()
        unknown[7]["note"] = "x"
        self.assertInvalid(unknown)
        not_dict = compliant()
        not_dict[3] = ["scene", 1]
        self.assertInvalid(not_dict)

    def test_rejects_malformed_values(self):
        cases = [
            ("scene", 0),
            ("scene", 4),
            ("scene", True),
            ("scene", 2.0),
            ("profile", "lidar"),
            ("profile", ["robot_rgbd"]),
            ("repeat", 2),
            ("repeat", False),
            ("arm", "Replay"),
            ("condition", "Clear"),
            ("condition", {"a": 1}),
            ("outcome", "skip"),
            ("reason", 0),
            ("elapsed_ns", -1),
            ("elapsed_ns", 10**15 + 1),
            ("elapsed_ns", True),
            ("elapsed_ns", 1.0),
        ]
        for field, value in cases:
            with self.subTest(field=field, value=value):
                rows = compliant()
                rows[0][field] = value
                self.assertInvalid(rows)
