"""Physical replay provenance must retain commands, not substitute measured state."""

import numpy as np
import pytest

pytest.importorskip("pybullet")

from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv, make_scene_spec
from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import TraceRecorder


def test_motor_trace_records_actual_targets_force_limits_and_temporal_alignment():
    with CausalDualFrankaEnv(scene=make_scene_spec(0)) as env:
        env.reset()
        recorder = TraceRecorder(env)
        expected = []
        for force_scale, width in ((0.25, 0.06), (0.75, 0.08)):
            robots = [env.world.robots[name] for name in ("left", "right")]
            env.step_joint_targets(
                {name: robot.arm_qpos() for name, robot in env.world.robots.items()},
                {"left": width, "right": 0.08},
                forces={
                    "left": env.config.gripper_force_n * force_scale,
                    "right": env.config.gripper_force_n,
                },
            )
            expected.append(
                (
                    [r.target_qpos.copy() for r in robots],
                    [r.target_width_m for r in robots],
                    [r.config.gripper_force_n * r.gripper_force_scale for r in robots],
                )
            )
        recorder.close()
        arrays = recorder.arrays()
        assert len(arrays["arm_qpos"]) == 3
        assert arrays["joint_servo_step"].all()
        for index, key in enumerate(("motor_joint_target", "motor_gripper_width_m", "motor_gripper_force_n")):
            np.testing.assert_array_equal(arrays[key], np.asarray([x[index] for x in expected]))
        assert (
            arrays["motor_gripper_width_m"][0, 0]
            == 0.08 - env.config.gripper_width_speed_m_s / env.config.physics.control_hz
        )
        assert arrays["motor_gripper_force_n"][1, 0] == 3 * arrays["motor_gripper_force_n"][0, 0]
