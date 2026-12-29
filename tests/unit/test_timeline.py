import unittest

from alpha_gym.data_engine.observed.timeline import check


def intent(i=0, step=0, tool="a", prior=None):
    return {"event": "intent", "id": i, "step": step, "tool": tool, "prior": [] if prior is None else prior}


def receipt(i=0, step=0, status="success"):
    return {"event": "receipt", "id": i, "step": step, "status": status}


class TimelineTests(unittest.TestCase):
    def reject(self, events, steps):
        with self.assertRaises(ValueError):
            check(events, steps)

    def test_empty_and_steps_bounds(self):
        check([], 0)
        check([intent(), receipt()], 0)
        check([intent(), receipt(step=1000000)], 1000000)
        one = [intent(), receipt(step=1)]
        for events, steps in (
            ([], -1),
            ([], False),
            ([], 1),
            (one, True),
            (one, 1.0),
            (one, "1"),
            (one, None),
            ([intent(), receipt(step=1000001)], 1000001),
        ):
            self.reject(events, steps)

    def test_valid_boundaries_and_all_statuses(self):
        tool48 = "b" + "0_" * 23 + "z"
        events = [
            intent(0, 0, "a", []),
            receipt(0, 1, "success"),
            intent(1, 1, "b0_", []),
            receipt(1, 1, "refused"),
            intent(2, 1, tool48, [0, 1]),
            receipt(2, 3, "uncertain"),
            intent(3, 3, "z_9", [0, 2]),
            receipt(3, 4, "terminal"),
        ]
        check(events, 4)

    def test_event_container_and_items(self):
        for events in ((), {}, [None], ["x"], [1]):
            self.reject(events, 0)

    def test_exact_keys_and_event_tags(self):
        for key in ("event", "id", "step", "tool", "prior"):
            e = intent()
            e.pop(key)
            self.reject([e, receipt()], 0)
        for key in ("event", "id", "step", "status"):
            e = receipt()
            e.pop(key)
            self.reject([intent(), e], 0)
        self.reject([{**intent(), "extra": 1}, receipt()], 0)
        self.reject([intent(), {**receipt(), "extra": 1}], 0)
        self.reject([{**intent(), "event": "receipt"}, receipt()], 0)
        self.reject([intent(), {**receipt(), "event": "intent"}], 0)

    def test_serial_pairs_ids_and_terminal(self):
        self.reject([intent()], 0)
        self.reject([receipt()], 0)
        self.reject([intent(), intent(1), receipt(1)], 0)
        self.reject([intent(1), receipt(1)], 0)
        self.reject([intent(), receipt(1)], 0)
        self.reject([intent(), receipt(), intent(2), receipt(2)], 0)
        self.reject([intent(), receipt(), receipt(1)], 0)
        self.reject([intent(0), receipt(0, 0, "terminal"), intent(1), receipt(1, 0)], 0)

    def test_start_step_tracks_clock(self):
        self.reject([intent(0, 1), receipt(0, 1)], 1)
        self.reject([intent(), receipt(0, 1), intent(1, 0), receipt(1, 1)], 1)
        self.reject([intent(), receipt(0, 1), intent(1, 2), receipt(1, 2)], 2)
        self.reject([intent(), receipt(0, 0, "refused"), intent(1, 1), receipt(1, 1)], 1)
        self.reject([intent(), receipt(0, 1, "refused")], 1)

    def test_receipt_bounds_and_status(self):
        self.reject([intent(), receipt(step=2)], 1)
        self.reject([intent(), receipt(step=0)], 1)
        self.reject([intent(), receipt(step=-1)], 0)
        self.reject([intent(), receipt(step=1), intent(1, 1), receipt(1, 0)], 1)
        self.reject([intent(), receipt(step=1), intent(1, 1), receipt(1, 2)], 1)
        for status in ("", "SUCCESS", "failed", None, 1):
            self.reject([intent(), receipt(0, 0, status)], 0)

    def test_tool_identifier(self):
        for tool in ("", "A", "1a", "_a", "a-b", "a b", "é", "a" * 49, 1, None):
            self.reject([intent(tool=tool), receipt()], 0)

    def test_prior_ids(self):
        prefix = [intent(0), receipt(0, 0), intent(1), receipt(1, 0)]
        for prior in ([0, 0], [2], [1, 0], [-1], [False], [0.0], (0,), "0", 0):
            self.reject([*prefix, intent(2, 0, prior=prior), receipt(2, 0)], 0)
        e = intent(2, 0)
        e["prior"] = None
        self.reject([*prefix, e, receipt(2, 0)], 0)

    def test_numeric_fields_are_plain_ints(self):
        for events, steps in (
            ([intent(False), receipt(0)], 0),
            ([intent(0), receipt(False)], 0),
            ([intent(0, False), receipt(0)], 0),
            ([intent(0), receipt(0, False)], 0),
            ([intent(0.0), receipt(0)], 0),
            ([intent(0, 0.0), receipt(0)], 0),
            ([intent(0), receipt(0.0)], 0),
            ([intent(0), receipt(0, 0.0)], 0),
        ):
            self.reject(events, steps)
