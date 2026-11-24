import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pybullet")
from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv
from alpha_gym.benchmarks.causal_dual_franka_composition.render import _scene_from_row, restore_frame
from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import composition_sim_config
from alpha_gym.simulations.controllers import JOINT_POSITION, JointTarget, joint_command
from alpha_gym.simulations.runtime_v2 import ActionCommand


def test_recorded_near_contact_width_is_an_exact_native_fixed_point():
    fixture = json.loads(
        (Path(__file__).parents[1] / "fixtures" / "recorded_native_width_boundary13.json").read_text()
    )
    trajectory = {key: np.asarray([value]) for key, value in fixture["state"].items()}
    with CausalDualFrankaEnv(
        scene=_scene_from_row(fixture["episode"]).runtime_scene, config=composition_sim_config()
    ) as env:
        env.reset()
        restore_frame(env, trajectory, 0)  # Recorded geometry fixture, never a rollout acceptance replay.
        for name, allowed in zip(env.robot_names, fixture["allowed_contacts"], strict=True):
            env.supervisor.set_allowed_contact(name, allowed or None)
        env.world.query_world()
        before = env.world.get_state()
        start = {name: robot.gripper_width() for name, robot in env.world.robots.items()}
        limited = env.supervisor._limit_widths(fixture["original_width_request"], start)
        # The recorded candidate was 0.996 nanometres past the strict 1mm
        # preventive reserve. It must be corrected before actual execution.
        assert limited["left"] > fixture["original_applied_action"][7]
        assert limited["left"] <= start["left"]
        assert limited == env.supervisor._limit_widths(limited, start)
        values = np.asarray(fixture["original_applied_action"], dtype=np.float64)
        values[7], values[16] = limited["left"], limited["right"]
        command = ActionCommand(values, JOINT_POSITION, "joint")
        np.testing.assert_array_equal(env.supervisor.preview_native_command(command).values, values)

        def encode(value):
            return json.dumps(
                value,
                sort_keys=True,
                default=lambda item: item.tolist() if isinstance(item, np.ndarray) else str(item),
            )

        assert encode(before) == encode(env.world.get_state())
        assert env.config.allowed_finger_penetration_m == 0.002
        assert env.config.preventive_finger_penetration_fraction == 0.5


def test_motor_writer_rejects_non_fixed_command_before_physics(monkeypatch):
    with CausalDualFrankaEnv() as env:
        env.reset()
        targets = {
            name: JointTarget("position", robot.arm_qpos(), 0.08, 20.0)
            for name, robot in env.world.robots.items()
        }
        command = joint_command(targets)
        changed = command.values.copy()
        changed[7] = np.nextafter(changed[7], 0)
        monkeypatch.setattr(
            env.supervisor,
            "preview_native_command",
            lambda _: ActionCommand(changed, JOINT_POSITION, "joint"),
        )
        before = env.world.physics_step
        with pytest.raises(RuntimeError, match="exact native-filter fixed point"):
            env.step(command)
        assert env.world.physics_step == before
        assert env.world.control_step == 0
