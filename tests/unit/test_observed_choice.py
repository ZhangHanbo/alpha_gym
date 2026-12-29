"""Behavior tests for alpha_gym.data_engine.observed.choice.choose."""

import unittest

from alpha_gym.data_engine.observed.choice import choose

REJECTION = (TypeError, ValueError, KeyError)


def make_signal(**changes):
    value = {"step": 4, "observed": 4, "visible": True, "reachable": True, "remaining": 2, "pending": False}
    value.update(changes)
    return value


class ObservedChoiceTests(unittest.TestCase):
    def test_pending_overrides_all_lower_priorities(self):
        value = make_signal(step=5, observed=0, visible=False, reachable=None, remaining=0, pending=True)
        self.assertEqual(choose(value), "verify", "pending=True must return verify despite zero budget")

    def test_zero_remaining_precedes_visibility_and_observation(self):
        value = make_signal(observed=0, visible=False, remaining=0)
        self.assertEqual(choose(value), "stop", "remaining=0 must return stop when pending is false")

    def test_invisible_and_stale_signals_observe(self):
        cases = [("invisible", make_signal(visible=False)), ("stale", make_signal(observed=3))]
        for label, value in cases:
            with self.subTest(case=label):
                self.assertEqual(choose(value), "observe", f"{label} signal must return observe")

    def test_reachable_values_select_final_choice(self):
        cases = ((None, "preview"), (False, "replan"), (True, "commit"))
        for reachable, expected in cases:
            with self.subTest(reachable=reachable):
                self.assertEqual(
                    choose(make_signal(reachable=reachable)),
                    expected,
                    f"reachable={reachable!r} must return {expected}",
                )

    def test_zero_step_and_observed_are_legal(self):
        value = make_signal(step=0, observed=0)
        self.assertEqual(choose(value), "commit", "zero-valued step and observed must be accepted")

    def test_rejects_non_dict_and_inexact_fields(self):
        for bad in (None, [], "signal"):
            with self.subTest(signal=bad):
                with self.assertRaises(REJECTION, msg="signal must be a dict"):
                    choose(bad)
        with self.assertRaises(REJECTION, msg="extra fields must be rejected"):
            choose(make_signal(extra=True))
        for field in make_signal():
            value = make_signal()
            del value[field]
            with self.subTest(missing=field):
                with self.assertRaises(REJECTION, msg=f"missing {field!r} must be rejected"):
                    choose(value)

    def test_rejects_invalid_numeric_fields(self):
        invalid = {
            "step": (True, -1, 1.0, None),
            "observed": (False, -1, 1.0, 5),
            "remaining": (True, -1, 2.0, None),
        }
        for field, values in invalid.items():
            for bad in values:
                value = make_signal()
                value[field] = bad
                with self.subTest(field=field, value=bad):
                    with self.assertRaises(REJECTION, msg=f"invalid {field} must be rejected"):
                        choose(value)

    def test_rejects_non_boolean_flags(self):
        for field, bad in (("visible", 1), ("pending", 0), ("reachable", 1)):
            value = make_signal()
            value[field] = bad
            with self.subTest(field=field, value=bad):
                with self.assertRaises(REJECTION, msg=f"invalid {field} must be rejected"):
                    choose(value)
