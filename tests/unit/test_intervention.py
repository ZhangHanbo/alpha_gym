import json
import unittest

from alpha_gym.data_engine.observed.study import isolated_stream


def events_fixture():
    return [
        {
            "step": 0,
            "tool": "locate",
            "observation": {"images": {"agentview": "A", "robot0_eye_in_hand": "W"}},
        },
        {"status": "success", "result": {"position": [0.2, 0.0, 0.1]}},
        {
            "step": 3,
            "tool": "monitor",
            "observation": {"images": {"agentview": "B", "robot0_eye_in_hand": "U"}},
        },
        {"status": "success", "result": {"v": 3}},
    ]


def without_prev(records):
    return [{key: value for key, value in record.items() if key != "prev"} for record in records]


class IsolatedStreamTests(unittest.TestCase):
    def decode(self, raw):
        self.assertIsInstance(raw, bytes)
        lines = raw.decode("utf-8").splitlines()
        records = [json.loads(line) for line in lines if line]
        for record in records:
            self.assertIsInstance(record, dict)
            self.assertIn("prev", record)
            self.assertIsInstance(record["prev"], str)
        return records

    def test_image_reference_changes_only_first_agentview(self):
        records = self.decode(isolated_stream(events_fixture(), "image_reference"))
        expected = events_fixture()
        expected[0]["observation"]["images"]["agentview"] = "B"
        self.assertEqual(without_prev(records), expected)
        self.assertEqual([r.get("step") for r in records], [0, None, 3, None])

    def test_image_reference_falls_back_to_w_without_distinct_later_frame(self):
        events = events_fixture()
        events[2]["observation"]["images"]["agentview"] = "A"
        records = self.decode(isolated_stream(events, "image_reference"))
        expected = events_fixture()
        expected[2]["observation"]["images"]["agentview"] = "A"
        expected[0]["observation"]["images"]["agentview"] = "W"
        self.assertEqual(without_prev(records), expected)

    def test_tool_value_moves_only_first_position_x_by_point_03(self):
        records = self.decode(isolated_stream(events_fixture(), "tool_value"))
        expected = events_fixture()
        expected[1]["result"]["position"][0] = 0.23
        clean = without_prev(records)
        self.assertAlmostEqual(clean[1]["result"]["position"][0], 0.23, places=9)
        clean[1]["result"]["position"][0] = 0.23
        self.assertEqual(clean, expected)
        self.assertEqual([r.get("step") for r in records], [0, None, 3, None])

    def test_missing_receipt_removes_only_final_record(self):
        records = self.decode(isolated_stream(events_fixture(), "missing_receipt"))
        self.assertEqual(without_prev(records), events_fixture()[:3])
        self.assertEqual([r.get("step") for r in records], [0, None, 3])

    def test_unknown_fault_name_raises_value_error(self):
        for fault in ("unknown", "", "image-reference"):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                isolated_stream(events_fixture(), fault)

    def test_input_is_unchanged_and_output_is_repeatable(self):
        for fault in ("image_reference", "tool_value", "missing_receipt"):
            with self.subTest(fault=fault):
                events = events_fixture()
                original = events_fixture()
                first = isolated_stream(events, fault)
                second = isolated_stream(events, fault)
                self.assertEqual(events, original)
                self.assertEqual(first, second)
                self.assertIsInstance(first, bytes)


if __name__ == "__main__":
    unittest.main()
