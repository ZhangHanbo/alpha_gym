import unittest

from alpha_gym.data_engine.observed.rates import summarize


def make_row(scene="a" * 64, public=False, expert=False, steps=0):
    return {
        "scene": scene,
        "public": public,
        "expert": expert,
        "steps": steps,
    }


class SummarizeTests(unittest.TestCase):
    def assert_rejected(self, rows, message):
        with self.assertRaises(Exception, msg=message):
            summarize(rows)

    def test_summary_counts_all_rows_and_all_public_steps(self):
        rows = [
            make_row("a" * 64, True, True, 5),
            make_row("b" * 64, True, False, 2),
            make_row("c" * 64, False, True, 7),
            make_row("d" * 64, False, False, 0),
        ]
        expected = {"total": 4, "paired": 1, "failed": 3, "public_steps": 14}
        self.assertEqual(
            summarize(rows),
            expected,
            "summary must count every row and include failed rows' steps",
        )

    def test_empty_and_duplicate_scenes_are_rejected(self):
        self.assert_rejected([], "empty rows must be rejected")
        self.assert_rejected(
            [make_row(), make_row()],
            "duplicate scene digests must be rejected",
        )

    def test_rows_have_exactly_the_required_fields(self):
        missing = make_row()
        missing.pop("steps")
        extra = make_row()
        extra["extra"] = 0
        for label, bad in (("missing", missing), ("extra", extra)):
            with self.subTest(field=label):
                self.assert_rejected([bad], "row fields must be exact")

    def test_scene_must_be_a_64_char_lowercase_hex_digest(self):
        for scene in ("A" * 64, "a" * 63, "a" * 65, "g" * 64, "", 7):
            with self.subTest(scene=scene):
                self.assert_rejected(
                    [make_row(scene=scene)],
                    "scene must be a 64-character lowercase hex digest",
                )

    def test_booleans_must_be_strict(self):
        for field in ("public", "expert"):
            for value in (1, 0, None, "true"):
                with self.subTest(field=field, value=value):
                    bad = make_row()
                    bad[field] = value
                    self.assert_rejected([bad], f"{field} must be a strict bool")

    def test_steps_must_be_nonnegative_plain_int(self):
        for value in (-1, 1.0, True, "1", None):
            with self.subTest(value=value):
                bad = make_row()
                bad["steps"] = value
                self.assert_rejected([bad], "steps must be a nonnegative plain int")

    def test_zero_steps_for_public_success_are_rejected(self):
        for expert in (False, True):
            with self.subTest(expert=expert):
                bad = make_row(public=True, expert=expert, steps=0)
                self.assert_rejected([bad], "public success needs positive steps")

    def test_rows_must_be_a_list_of_dicts(self):
        for rows in (None, "not a list"):
            with self.subTest(rows=rows):
                self.assert_rejected(rows, "rows must be a list of dicts")
        self.assert_rejected(["not a dict"], "each row must be a dict")


if __name__ == "__main__":
    unittest.main()
