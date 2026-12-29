import unittest

from alpha_gym.data_engine.observed.windows import owner_step, view_steps


class ViewStepsContractTest(unittest.TestCase):
    def test_zero_action_and_single_state_windows_return_start(self):
        self.assertEqual(view_steps(0, 0, 0), (0,))
        self.assertEqual(view_steps(0, 0, 0, limit=2), (0,))
        self.assertEqual(view_steps(5, 3, 3), (3,))
        self.assertEqual(view_steps(1000000, 1000000, 1000000, limit=128), (1000000,))

    def test_includes_endpoints_and_caps_count_by_window_span(self):
        self.assertEqual(view_steps(10, 2, 6, limit=2), (2, 6))
        self.assertEqual(view_steps(10, 2, 6, limit=5), (2, 3, 4, 5, 6))
        self.assertEqual(view_steps(10, 2, 6, limit=128), (2, 3, 4, 5, 6))

    def test_uses_floor_integer_interpolation_with_start_offset(self):
        self.assertEqual(view_steps(100, 0, 10, limit=4), (0, 3, 6, 10))
        self.assertEqual(view_steps(100, 5, 15, limit=4), (5, 8, 11, 15))
        self.assertEqual(
            view_steps(1000000, 0, 1000000, limit=3),
            (0, 500000, 1000000),
        )

    def test_default_limit_is_nine(self):
        self.assertEqual(
            view_steps(100, 10, 90),
            (10, 20, 30, 40, 50, 60, 70, 80, 90),
        )

    def test_maximum_episode_and_limit_preserve_contract_shape(self):
        result = view_steps(1000000, 0, 1000000, limit=128)
        self.assertIs(type(result), tuple)
        self.assertEqual(len(result), 128)
        self.assertEqual((result[0], result[-1]), (0, 1000000))
        self.assertTrue(all(type(index) is int for index in result))
        self.assertEqual(result, tuple(sorted(set(result))))

    def test_rejects_bool_non_integers_and_none(self):
        invalid_calls = [
            ((True, 0, 0), {}),
            ((1, True, 1), {}),
            ((1, 0, True), {}),
            ((1.0, 0, 1), {}),
            ((1, 0.0, 1), {}),
            ((1, 0, 1.0), {}),
            (("1", 0, 1), {}),
            ((1, None, 1), {}),
            ((1, 0, "1"), {}),
            ((1, 0, 1), {"limit": True}),
            ((1, 0, 1), {"limit": 2.0}),
            ((1, 0, 1), {"limit": None}),
        ]
        for args, kwargs in invalid_calls:
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(ValueError):
                view_steps(*args, **kwargs)

    def test_rejects_out_of_range_values(self):
        invalid_calls = [
            ((-1, 0, 0), {}),
            ((1000001, 0, 0), {}),
            ((5, -1, 2), {}),
            ((5, 0, 6), {}),
            ((5, 4, 3), {}),
            ((0, 0, 1), {}),
            ((5, 0, 5), {"limit": 1}),
            ((5, 0, 5), {"limit": 129}),
            ((5, 0, 5), {"limit": 0}),
            ((5, 0, 5), {"limit": -1}),
        ]
        for args, kwargs in invalid_calls:
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(ValueError):
                view_steps(*args, **kwargs)


class OwnerStepContractTest(unittest.TestCase):
    def test_nonterminal_frames_return_their_action(self):
        for frame in range(5):
            with self.subTest(frame=frame):
                self.assertEqual(owner_step(5, frame), frame)
        self.assertEqual(owner_step(1, 0), 0)
        self.assertEqual(owner_step(1000000, 999999), 999999)

    def test_terminal_frame_returns_none(self):
        self.assertIsNone(owner_step(0, 0))
        self.assertIsNone(owner_step(5, 5))
        self.assertIsNone(owner_step(1000000, 1000000))

    def test_rejects_bool_and_non_integer_arguments(self):
        invalid_calls = [
            (True, 0),
            (1, False),
            (1.0, 0),
            (1, 0.0),
            ("1", 0),
            (1, None),
            (None, 0),
        ]
        for args in invalid_calls:
            with self.subTest(args=args), self.assertRaises(ValueError):
                owner_step(*args)

    def test_rejects_out_of_range_steps_and_frames(self):
        invalid_calls = [
            (-1, 0),
            (1000001, 0),
            (5, -1),
            (5, 6),
            (0, 1),
        ]
        for args in invalid_calls:
            with self.subTest(args=args), self.assertRaises(ValueError):
                owner_step(*args)


if __name__ == "__main__":
    unittest.main()
