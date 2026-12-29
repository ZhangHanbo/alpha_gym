import unittest

import numpy as np

from alpha_gym.data_engine.observed.panda import Panda

JOINTS = np.array([0.0, -0.2, 0.0, -2.4, 0.0, 2.1, 0.72])
POSITION = np.array([0.2, 0.0, 1.2])
QUAT_XYZW = np.array([1.0, 0.0, 0.0, 0.0])
QUAT_WXYZ = np.array([0.0, 1.0, 0.0, 0.0])


class ObservedPandaTest(unittest.TestCase):
    def setUp(self):
        self.arm = Panda.calibrate(self.measurement())

    @staticmethod
    def measurement(*, joints=JOINTS, position=POSITION, quaternion=QUAT_XYZW):
        return {
            "robot0_joint_pos": np.array(joints, dtype=float, copy=True),
            "robot0_eef_pos": np.array(position, dtype=float, copy=True),
            "robot0_eef_quat": np.array(quaternion, dtype=float, copy=True),
        }

    def test_exact_calibration(self):
        position, rotation = self.arm.fk(JOINTS)
        self.assertEqual((np.shape(position), np.shape(rotation)), ((3,), (3, 3)))
        self.assertTrue(np.allclose(position, POSITION, atol=1e-9))
        expected_rotation = np.diag([1.0, -1.0, -1.0])
        self.assertTrue(np.allclose(rotation, expected_rotation, atol=1e-9))
        self.assertTrue(np.allclose(self.arm.drift(self.measurement()), (0.0, 0.0), atol=1e-9))

    def test_quaternion_sign_symmetry(self):
        original = self.arm.drift(self.measurement())
        flipped = self.arm.drift(self.measurement(quaternion=-QUAT_XYZW))
        self.assertTrue(np.allclose(flipped, original, atol=1e-9))

    def test_target_at_current_position(self):
        result = self.arm.preview(self.measurement(), POSITION, QUAT_WXYZ)
        self.assertEqual((result["status"], result["collision_scope"]), ("success", "none"))
        self.assertIsInstance(result["joint_target"], list)
        self.assertEqual(len(result["joint_target"]), 7)
        self.assertLess(abs(result["angle_error_rad"]), 1e-4)
        self.assertLess(result["position_error_m"], 1e-4)
        self.assertTrue(np.isfinite(result["min_margin_rad"]))

    def test_very_far_target_is_refused(self):
        result = self.arm.preview(self.measurement(), [100.0, 100.0, 100.0], QUAT_WXYZ)
        self.assertEqual((result["status"], result["collision_scope"]), ("refused", "none"))

    def test_inconsistent_encoder_offset_is_uncertain(self):
        shifted = self.measurement(position=POSITION + np.array([0.04, 0.0, 0.0]))
        drift = self.arm.drift(shifted)
        self.assertTrue(np.allclose(drift, (0.04, 0.0), atol=1e-9))
        result = self.arm.preview(shifted, POSITION, QUAT_WXYZ)
        self.assertEqual((result["status"], result["collision_scope"]), ("uncertain", "none"))

    def test_invalid_inputs_raise_value_error(self):
        invalid_calls = (
            lambda: Panda.calibrate(self.measurement(joints=np.zeros(6))),
            lambda: Panda.calibrate(self.measurement(position=np.zeros(2))),
            lambda: Panda.calibrate(self.measurement(quaternion=np.zeros(3))),
            lambda: Panda.calibrate(self.measurement(joints=[np.nan] * 7)),
            lambda: Panda.calibrate(self.measurement(position=[np.inf, 0.0, 0.0])),
            lambda: Panda.calibrate(self.measurement(quaternion=[0.0, np.nan, 0.0, 0.0])),
            lambda: self.arm.fk(np.zeros(6)),
            lambda: self.arm.drift(self.measurement(joints=np.zeros(6))),
            lambda: self.arm.preview(self.measurement(), np.zeros(2), QUAT_WXYZ),
            lambda: self.arm.preview(self.measurement(), POSITION, np.zeros(3)),
        )
        for call in invalid_calls:
            with self.assertRaises(ValueError):
                call()
