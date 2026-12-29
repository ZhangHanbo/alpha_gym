import copy
import unittest

from alpha_gym.data_engine.observed.samples import examples


def make_events(steps=None, n=None):
    if steps is None:
        steps = [(i, i + 1) for i in range(n)]
    events = []
    for i, (s, e) in enumerate(steps):
        events.append(
            {
                "event": "intent",
                "id": i,
                "step": s,
                "prior": list(range(i)),
                "tool": "sense",
                "observation": {"step": s, "images": {"wrist": "frame"}},
                "arguments": {"target": "item"},
                "goal": "measure",
                "facts": {"visible": True},
            }
        )
        events.append(
            {
                "event": "receipt",
                "id": i,
                "step": e,
                "status": "success",
                "result": {"code": i},
            }
        )
    return events


class TestCausalBoundary(unittest.TestCase):
    def test_shape_and_zero_step_order(self):
        steps = [(0, 0), (0, 1), (1, 1), (1, 3)]
        events = make_events(steps=steps)
        out = examples(events)
        self.assertEqual(len(out), len(steps))
        for i, (s, e) in enumerate(steps):
            intent = events[2 * i]
            sample = out[i]
            self.assertEqual(set(sample), {"input", "target", "span"})
            self.assertEqual(sample["span"], [s, e])
            self.assertEqual(sample["input"]["observation"], intent["observation"])
            self.assertEqual(
                sample["target"],
                {k: intent[k] for k in ("tool", "arguments", "goal", "facts")},
            )
            history = sample["input"]["history"]
            self.assertEqual([h["id"] for h in history], list(range(i)))
            self.assertEqual(
                history,
                [
                    {
                        "id": j,
                        "tool": "sense",
                        "arguments": {"target": "item"},
                        "status": "success",
                        "result": {"code": j},
                    }
                    for j in range(i)
                ],
            )

    def test_history_cap_keeps_eight_most_recent_in_order(self):
        out = examples(make_events(n=12))
        for i in range(12):
            history = out[i]["input"]["history"]
            self.assertEqual(
                [h["id"] for h in history],
                list(range(max(0, i - 8), i)),
            )
            for entry in history:
                self.assertEqual(
                    set(entry),
                    {"id", "tool", "arguments", "status", "result"},
                )
                self.assertEqual(entry["status"], "success")
                self.assertEqual(entry["result"], {"code": entry["id"]})

    def test_temporal_noninterference(self):
        n = 6
        baseline = examples(make_events(n=n))
        for k in range(n):
            events = make_events(n=n)
            for j in range(k, n):
                events[2 * j + 1]["result"] = {"code": 1000 + j}
            changed = examples(events)
            for i in range(k + 1):
                self.assertEqual(changed[i], baseline[i], (k, i))

    def test_missing_or_invalid_prior_indices_raise_value_error(self):
        missing = make_events(n=3)
        missing[4]["prior"] = [0]
        with self.assertRaises(ValueError):
            examples(missing)
        invalid = make_events(n=3)
        invalid[4]["prior"] = [0, 1, 9]
        with self.assertRaises(ValueError):
            examples(invalid)

    def test_missing_or_invalid_observation_step_raises_value_error(self):
        invalid = make_events(n=3)
        invalid[2]["observation"]["step"] = 99
        with self.assertRaises(ValueError):
            examples(invalid)
        missing = make_events(n=3)
        del missing[2]["observation"]["step"]
        with self.assertRaises(ValueError):
            examples(missing)

    def test_mutating_returned_history_is_isolated(self):
        events = make_events(n=5)
        source = copy.deepcopy(events)
        out = examples(events)
        snapshot = copy.deepcopy(out)
        history = out[3]["input"]["history"]
        history.pop()
        history[0]["result"]["code"] = -1
        history[0]["arguments"]["target"] = "changed"
        history[0]["status"] = "failed"
        history.append(
            {
                "id": 99,
                "tool": "x",
                "arguments": {},
                "status": "success",
                "result": {},
            }
        )
        self.assertEqual(events, source)
        self.assertEqual(out[2], snapshot[2])
        self.assertEqual(out[4], snapshot[4])
