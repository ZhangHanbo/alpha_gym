"""Public contract tests for index_calls."""

import unittest

from alpha_gym.data_engine.observed.navigation import index_calls


class _IntSubclass(int):
    pass


class _ListSubclass(list):
    pass


class IndexCallsContractTests(unittest.TestCase):
    def test_single_call_reports_only_its_observed_start(self):
        self.assertEqual(
            index_calls([(0, 4)], 4),
            {"owners": [0, 0, 0, 0], "at": {0: [0]}, "next": [None]},
        )

    def test_zero_width_calls_at_all_boundaries(self):
        spans = [(0, 0), (0, 2), (2, 2), (2, 2), (2, 5), (5, 5)]
        self.assertEqual(
            index_calls(spans, 5),
            {
                "owners": [1, 1, 4, 4, 4],
                "at": {0: [0, 1], 2: [2, 3, 4], 5: [5]},
                "next": [1, 4, 4, 4, None, None],
            },
        )

    def test_empty_spans_valid_only_for_zero_actions(self):
        self.assertEqual(
            index_calls([], 0),
            {"owners": [], "at": {}, "next": []},
        )
        with self.assertRaises(ValueError):
            index_calls([], 1)

    def test_zero_actions_may_have_zero_width_observations(self):
        self.assertEqual(
            index_calls([(0, 0), (0, 0)], 0),
            {"owners": [], "at": {0: [0, 1]}, "next": [None, None]},
        )

    def test_result_shape(self):
        result = index_calls([(0, 1)], 1)
        self.assertIsInstance(result, dict)
        self.assertEqual(set(result), {"owners", "at", "next"})
        for key, kind in (("owners", list), ("at", dict), ("next", list)):
            self.assertIsInstance(result[key], kind)

    def test_maximum_steps_is_accepted(self):
        result = index_calls([(0, 1_000_000)], 1_000_000)
        self.assertEqual(result["owners"], [0] * 1_000_000)
        self.assertEqual(result["at"], {0: [0]})
        self.assertEqual(result["next"], [None])

    def test_maximum_span_count_is_accepted(self):
        result = index_calls([(0, 0)] * 100_000, 0)
        self.assertEqual(result["owners"], [])
        self.assertEqual(result["at"], {0: list(range(100_000))})
        self.assertEqual(result["next"], [None] * 100_000)

    def test_span_count_above_limit_is_rejected(self):
        with self.assertRaises(ValueError):
            index_calls([(0, 0)] * 100_001, 0)

    def test_malformed_partitions_raise_value_error(self):
        cases = (
            ([(0, 0)], 1),
            ([(0, 1)], 2),
            ([(0, 2)], 1),
            ([(1, 1)], 1),
            ([(0, 1), (2, 2)], 2),
            ([(0, 2), (1, 2)], 2),
            ([(0, 2), (2, 1)], 2),
            ([(-1, 0)], 0),
            ([(0, 1), (1, 1)], 2),
            ([(0, 2), (2, 2)], 1),
        )
        for spans, steps in cases:
            with self.subTest(spans=spans, steps=steps), self.assertRaises(ValueError):
                index_calls(spans, steps)

    def test_non_list_or_non_pair_spans_raise_value_error(self):
        cases = (
            ((0, 1),),
            _ListSubclass([(0, 1)]),
            iter([(0, 1)]),
            None,
            [[0, 1]],
            [(0,)],
            [(0, 1, 2)],
            ["01"],
            [None],
        )
        for spans in cases:
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                index_calls(spans, 1)

    def test_strict_built_in_integers_are_required(self):
        cases = (
            ([(False, 1)], 1),
            ([(0, True)], 1),
            ([(_IntSubclass(0), 1)], 1),
            ([(0, _IntSubclass(1))], 1),
            ([(0.0, 1)], 1),
            ([(0, 1.0)], 1),
            ([("0", 1)], 1),
            ([(0, 1)], True),
            ([], False),
            ([(0, 1)], 1.0),
            ([(0, 1)], _IntSubclass(1)),
        )
        for spans, steps in cases:
            with self.subTest(spans=spans, steps=steps), self.assertRaises(ValueError):
                index_calls(spans, steps)

    def test_steps_bounds_and_other_types_raise_value_error(self):
        cases = (
            ([(0, 1_000_001)], 1_000_001),
            ([], -1),
            ([(0, 1)], None),
            ([(0, 1)], "1"),
        )
        for spans, steps in cases:
            with self.subTest(spans=spans, steps=steps), self.assertRaises(ValueError):
                index_calls(spans, steps)

    def test_pure_and_non_mutating(self):
        spans = [(0, 0), (0, 1), (1, 1), (1, 3), (3, 3)]
        snapshot = list(spans)
        first = index_calls(spans, 3)
        self.assertEqual(spans, snapshot)
        self.assertEqual(index_calls(spans, 3), first)
        self.assertEqual(spans, snapshot)
