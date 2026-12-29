import unittest

from alpha_gym.data_engine.engineering import describe_problem

A, B, C = "a" * 64, "b" * 64, "c" * 64
TASK = "libero_classic/libero_goal/8"
KEYS = {"schema", "domain", "task", "profile", "split", "scenes", "source", "suite", "baseline", "checks"}


def params(**changes):
    values = {
        "task": TASK,
        "profile": "robot_rgbd",
        "split": "train",
        "source": A,
        "suite": B,
        "baseline": C,
        "scene_keys": [B, A],
    }
    values.update(changes)
    return values


class EngineeringProblemTests(unittest.TestCase):
    def test_valid_result_and_sorted_scenes(self):
        result = describe_problem(**params())
        self.assertEqual(set(result), KEYS)
        self.assertEqual(result["schema"], "alpha.engineering.problem/1")
        self.assertEqual((result["task"], result["profile"], result["split"]), (TASK, "robot_rgbd", "train"))
        self.assertEqual(result["scenes"], [A, B])
        self.assertEqual((result["source"], result["suite"], result["baseline"]), (A, B, C))

    def test_supported_alternatives(self):
        benchmark = describe_problem(**params(profile="benchmark_rgb"))
        self.assertEqual(benchmark["profile"], "benchmark_rgb")
        service_task = TASK + "@service"
        service = describe_problem(**params(task=service_task))
        self.assertEqual(service["task"], service_task)

    def test_rejects_disallowed_splits(self):
        for split in (None, 7, "test", "validation", "dev", ""):
            with self.subTest(split=split), self.assertRaises(ValueError):
                describe_problem(**params(split=split))

    def test_rejects_unsupported_task_and_profile(self):
        for task in (None, 7, "libero_classic/libero_goal/7", "libero_object/8"):
            with self.subTest(task=task), self.assertRaises(ValueError):
                describe_problem(**params(task=task))
        for profile in (None, 7, "rgb", "ROBOT_RGBD", ""):
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                describe_problem(**params(profile=profile))

    def test_rejects_invalid_or_duplicate_scene_keys(self):
        cases = ([], [A, A], (A,), A, None, [A, "A" * 64], [A, None])
        for scene_keys in cases:
            with self.subTest(scene_keys=scene_keys), self.assertRaises(ValueError):
                describe_problem(**params(scene_keys=scene_keys))

    def test_rejects_malformed_hashes(self):
        malformed = (None, 7, "", "A" * 64, "a" * 63, "g" * 64)
        for field in ("source", "suite", "baseline"):
            for value in malformed:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    describe_problem(**params(**{field: value}))
        for value in malformed:
            with self.subTest(scene_key=value), self.assertRaises(ValueError):
                describe_problem(**params(scene_keys=[A, value]))
