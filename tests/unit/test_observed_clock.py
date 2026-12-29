import unittest

from alpha_gym.data_engine.observed.clock import owners


def _sample():
    return [
        {"id": 0, "start": 0, "end": 2, "prior": []},
        {"id": 1, "start": 2, "end": 2, "prior": [0]},
        {"id": 2, "start": 2, "end": 2, "prior": [0, 1]},
        {"id": 3, "start": 2, "end": 5, "prior": [0, 1, 2]},
    ]


class ObservedClockTests(unittest.TestCase):
    def reject(self, turns, steps, observations, message):
        with self.assertRaises((TypeError, ValueError), msg=message):
            owners(turns, steps, observations)

    def test_maps_actions_to_owners_and_skips_empty_turns(self):
        self.assertEqual(owners(_sample(), 5, 6), [0, 0, 3, 3, 3], "every action must map to its turn")
        edge = [
            {"id": 0, "start": 0, "end": 0, "prior": []},
            {"id": 1, "start": 0, "end": 1, "prior": [0]},
            {"id": 2, "start": 1, "end": 1, "prior": [0, 1]},
        ]
        self.assertEqual(owners(edge, 1, 2), [1], "leading and trailing empty turns must be allowed")

    def test_zero_and_maximum_step_counts(self):
        empty = [{"id": 0, "start": 0, "end": 0, "prior": []}, {"id": 1, "start": 0, "end": 0, "prior": [0]}]
        for turns in ([], empty):
            self.assertEqual(owners(turns, 0, 1), [], "zero steps produce no owners")
        turn = {"id": 0, "start": 0, "end": 1000000, "prior": []}
        result = owners([turn], 1000000, 1000001)
        self.assertEqual(
            (len(result), result[0], result[-1]),
            (1000000, 0, 0),
            "the inclusive maximum step count must work",
        )

    def test_rejects_bad_clock_values(self):
        for steps in (True, -1, 1.0, "5"):
            self.reject(_sample(), steps, 6, f"invalid steps {steps!r} must be rejected")
        for observations in (True, -1, 0, 5, 7, 6.0, "6"):
            self.reject(_sample(), 5, observations, f"invalid observations {observations!r} must be rejected")
        self.reject([], 1, 2, "empty turns are allowed only for zero steps")
        big = [{"id": 0, "start": 0, "end": 1000001, "prior": []}]
        self.reject(big, 1000001, 1000002, "steps above one million must be rejected")

    def test_rejects_bad_turn_shapes_fields_and_ids(self):
        for turns in (tuple(_sample()), None, "not a list"):
            self.reject(turns, 5, 6, f"turn container {turns!r} must be rejected")
        self.reject(["not a dict"], 5, 6, "every turn must be a dict")
        bad = _sample()
        bad[0]["extra"] = 1
        self.reject(bad, 5, 6, "undeclared turn fields must be rejected")
        for key in ("id", "start", "end", "prior"):
            bad = _sample()
            del bad[-1][key]
            self.reject(bad, 5, 6, f"missing field {key!r} must be rejected")
        for index, value in ((0, 1), (1, 0), (1, False), (1, -1), (2, 2.0), (3, 9)):
            bad = _sample()
            bad[index]["id"] = value
            self.reject(bad, 5, 6, f"invalid consecutive id {value!r} must be rejected")

    def test_rejects_bad_ranges_gaps_and_overlaps(self):
        cases = (
            (0, -1, 2, "range clocks must be nonnegative"),
            (0, 1, 2, "the first turn must begin at zero"),
            (0, 0, 3, "turns must not overlap"),
            (2, 3, 3, "turns must not leave gaps"),
            (3, 1, 5, "empty turns do not permit overlap"),
            (3, 2, 4, "the final turn must end at steps"),
            (3, 2, 6, "turns must not extend past steps"),
            (1, 2, 1, "a turn cannot end before it starts"),
            (0, False, 2, "range clocks must be plain integers"),
            (0, 0, 2.0, "range clocks must be plain integers"),
            (0, 0, "2", "range clocks must be plain integers"),
        )
        for index, start, end, why in cases:
            bad = _sample()
            bad[index]["start"], bad[index]["end"] = start, end
            self.reject(bad, 5, 6, why)

    def test_rejects_bad_prior_lists(self):
        cases = (
            ((0,), "prior must be a list"),
            ([0, 0], "prior ids must be distinct and increasing"),
            ([2, 1], "prior ids must be strictly increasing"),
            ([0, 3], "prior ids must refer to earlier turns"),
            ([-1], "prior ids must be nonnegative"),
            ([False], "prior ids must be plain integers"),
            ([0.0], "prior ids must be plain integers"),
            (["0"], "prior ids must be plain integers"),
        )
        for value, why in cases:
            bad = _sample()
            bad[3]["prior"] = value
            self.reject(bad, 5, 6, why)
