import copy
import unittest

from alpha_gym.data_engine.observed.samples import examples


def _pair(i, start, end):
    intent = {
        "id": i,
        "event": "intent",
        "step": start,
        "prior": list(range(i)),
        "observation": {"step": start, "view": {"pair": i}, "details": {"public": "ok"}},
        "tool": f"tool-{i}",
        "arguments": {"args": {"pair": i}},
        "goal": f"goal-{i}",
        "facts": {"facts": {"pair": i}},
        "secret": f"intent-secret-{i}",
        "clock_ns": 100 + i,
        "hashes": {"intent": i},
    }
    receipt = {
        "id": i,
        "event": "receipt",
        "step": end,
        "status": "ok",
        "result": {"result": {"pair": i}},
        "secret": f"receipt-secret-{i}",
        "clock_ns": 200 + i,
        "hashes": {"receipt": i},
    }
    return intent, receipt


def _stream(widths):
    events = []
    step = 0
    for i, width in enumerate(widths):
        intent, receipt = _pair(i, step, step + width)
        events.extend((intent, receipt))
        step = receipt["step"]
    return events


class ExamplesTests(unittest.TestCase):
    def _assert_invalid(self, events):
        with self.assertRaises(ValueError):
            examples(events)

    def test_single_zero_length_pair_exact_output(self):
        expected = {
            "input": {
                "observation": {"step": 0, "view": {"pair": 0}, "details": {"public": "ok"}},
                "history": [],
            },
            "target": {
                "tool": "tool-0",
                "arguments": {"args": {"pair": 0}},
                "goal": "goal-0",
                "facts": {"facts": {"pair": 0}},
            },
            "span": [0, 0],
        }
        self.assertEqual(examples(_stream([0])), [expected])

    def test_history_is_ordered_window_of_eight_previous_pairs(self):
        events = _stream([0, 2, 0, 1, 3, 0, 0, 2, 1, 0, 4])
        output = examples(events)
        self.assertEqual(len(output), 11)
        for i, sample in enumerate(output):
            start = events[2 * i]["step"]
            end = events[2 * i + 1]["step"]
            history = []
            for j in range(max(0, i - 8), i):
                history.append(
                    {
                        "id": j,
                        "tool": events[2 * j]["tool"],
                        "arguments": events[2 * j]["arguments"],
                        "status": events[2 * j + 1]["status"],
                        "result": events[2 * j + 1]["result"],
                    }
                )
            self.assertEqual(
                sample,
                {
                    "input": {
                        "observation": events[2 * i]["observation"],
                        "history": history,
                    },
                    "target": {
                        "tool": events[2 * i]["tool"],
                        "arguments": events[2 * i]["arguments"],
                        "goal": events[2 * i]["goal"],
                        "facts": events[2 * i]["facts"],
                    },
                    "span": [start, end],
                },
            )

    def test_rejects_empty_and_mispaired_streams(self):
        self._assert_invalid([])
        self._assert_invalid(_stream([0])[:1])
        mutations = (
            lambda e: e[1].__setitem__("event", "done"),
            lambda e: e[1].__setitem__("id", 1),
            lambda e: e[1].__setitem__("event", "intent"),
        )
        for mutate in mutations:
            events = _stream([0])
            mutate(events)
            self._assert_invalid(events)

    def test_rejects_missing_fields_bad_types_and_bool_integers(self):
        mutations = [
            ("missing prior", lambda e: e[0].pop("prior")),
            ("empty tool", lambda e: e[0].__setitem__("tool", "")),
            ("non-string goal", lambda e: e[0].__setitem__("goal", 3)),
            ("arguments list", lambda e: e[0].__setitem__("arguments", [])),
            ("observation list", lambda e: e[0].__setitem__("observation", [])),
            ("facts list", lambda e: e[0].__setitem__("facts", [])),
            ("empty status", lambda e: e[1].__setitem__("status", "")),
            ("result list", lambda e: e[1].__setitem__("result", [])),
            ("intent id bool", lambda e: e[0].__setitem__("id", False)),
            ("receipt id bool", lambda e: e[1].__setitem__("id", False)),
            ("intent step bool", lambda e: e[0].__setitem__("step", False)),
            ("receipt step bool", lambda e: e[1].__setitem__("step", False)),
            ("observation step bool", lambda e: e[0]["observation"].__setitem__("step", False)),
            ("prior entry bool", lambda e: e[2]["prior"].__setitem__(0, False)),
            ("prior missing history", lambda e: e[2].__setitem__("prior", [])),
        ]
        for name, mutate in mutations:
            events = _stream([0, 0])
            mutate(events)
            with self.subTest(name):
                self._assert_invalid(events)

    def test_rejects_step_prior_and_observation_violations(self):
        events = _stream([0])
        events[0]["step"] = 1
        events[0]["observation"]["step"] = 1
        events[1]["step"] = 1
        self._assert_invalid(events)  # first intent must be 0

        events = _stream([2, 0])
        events[3]["step"] = 1
        self._assert_invalid(events)  # receipt precedes its intent

        events = _stream([2, 0])
        events[2]["step"] = 1
        events[2]["observation"]["step"] = 1
        self._assert_invalid(events)  # next intent != prior receipt

        events = _stream([0])
        events[0]["observation"]["step"] = 1
        self._assert_invalid(events)  # observation step mismatch

        events = _stream([0, 0, 0])
        events[4]["prior"] = [1, 0]
        self._assert_invalid(events)  # prior order

    def test_immutability_and_no_reference_sharing(self):
        events = _stream([1, 2, 0])
        source_before = copy.deepcopy(events)
        output = examples(events)
        output_before = copy.deepcopy(output)
        self.assertEqual(events, source_before)
        self.assertIsNot(output[0]["input"]["observation"], events[0]["observation"])
        self.assertIsNot(output[0]["input"]["observation"]["view"], events[0]["observation"]["view"])
        self.assertIsNot(output[0]["target"]["arguments"], events[0]["arguments"])
        self.assertIsNot(output[1]["input"]["history"][0]["arguments"], output[0]["target"]["arguments"])
        self.assertIsNot(output[1]["input"]["history"][0]["result"], events[1]["result"])

        events[0]["observation"]["view"]["pair"] = 900
        events[0]["arguments"]["args"]["pair"] = 901
        events[0]["facts"]["facts"]["pair"] = 902
        events[1]["result"]["result"]["pair"] = 903
        events[2]["arguments"]["args"]["pair"] = 904
        events[3]["result"]["result"]["pair"] = 905
        self.assertEqual(output, output_before)
        source_after = copy.deepcopy(events)

        output[0]["input"]["observation"]["view"]["pair"] = 910
        output[0]["target"]["arguments"]["args"]["pair"] = 911
        output[0]["target"]["facts"]["facts"]["pair"] = 912
        self.assertEqual(output[1], output_before[1])
        self.assertEqual(output[2], output_before[2])

        output[1]["input"]["history"][0]["arguments"]["args"]["pair"] = 920
        output[1]["input"]["history"][0]["result"]["result"]["pair"] = 921
        output[1]["target"]["arguments"]["args"]["pair"] = 922
        self.assertEqual(output[2], output_before[2])

        output[2]["input"]["observation"]["view"]["pair"] = 930
        output[2]["input"]["history"][1]["arguments"]["args"]["pair"] = 931
        output[2]["input"]["history"][1]["result"]["result"]["pair"] = 932
        self.assertEqual(events, source_after)
