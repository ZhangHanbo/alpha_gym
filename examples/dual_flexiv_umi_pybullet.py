#!/usr/bin/env python3
"""Run a deterministic R1 dual-Flexiv/UMI3 PyBullet smoke sequence."""

from __future__ import annotations

import argparse
import contextlib
import json
import time

import numpy as np

from alpha_gym.simulations.pybullet.flexiv_config import DualFlexivConfig
from alpha_gym.simulations.pybullet.flexiv_umi_action import (
    ACTION_CONTRACT,
    ACTION_FRAME,
    hold_umi_action,
)
from alpha_gym.simulations.pybullet.flexiv_world import DualFlexivWorld, FlexivBoxObjectSpec
from alpha_gym.simulations.runtime_v2 import ActionCommand


def run(*, gui: bool, asset_root: str | None, hold_seconds: float) -> dict:
    config = DualFlexivConfig(asset_root=asset_root)
    table_surface = config.table_center[2] + config.table_half_extents[2]
    cube = FlexivBoxObjectSpec(
        name="demo_cube",
        half_extents=(0.025, 0.025, 0.025),
        position=(-0.24, -1.12, table_surface + 0.025),
    )
    with DualFlexivWorld(config=config, objects=(cube,), gui=gui) as world:
        initial_tcp = {name: world.robot_state(name).ee_pose_wxyz.copy() for name in world.robot_names}
        hold = world.step(hold_umi_action())
        values = hold_umi_action(
            right_gripper_normalized=0.9, left_gripper_normalized=0.5
        ).values.copy()
        values[2] = 0.003
        command = ActionCommand(values, ACTION_CONTRACT, ACTION_FRAME)
        moved = world.step(command)
        world.step_physics(120)
        cameras = {
            name: {
                "shape": list(world.render(name).rgb.shape),
                "rgb_standard_deviation": float(world.render(name).rgb.std()),
            }
            for name in world.CAMERA_NAMES
        }
        result = {
            "asset_root": str(world.model.asset_root),
            "urdf_sha256": world.model.model_sha256,
            "body_id": world.model.body_id,
            "joint_nodes": world.p.getNumJoints(world.model.body_id, physicsClientId=world.client),
            "movable_dof": len(world.model.movable_joint_ids),
            "policy_action_contract": command.contract,
            "policy_arm_order": list(world.robot_names),
            "hold_accepted": hold.info["accepted"],
            "relative_move_accepted": moved.info["accepted"],
            "ik": moved.info["ik"],
            "initial_tcp_wxyz": {name: values.tolist() for name, values in initial_tcp.items()},
            "final_gripper_width_m": {
                name: world.robot_state(name).gripper_width_m for name in world.robot_names
            },
            "cameras": cameras,
            "robot_scene_collisions_enabled": config.enable_robot_scene_collisions,
            "dynamics_validated": False,
        }
        print(json.dumps(result, indent=2, ensure_ascii=False))
        if not hold.info["accepted"] or not moved.info["accepted"]:
            raise RuntimeError("dual-Flexiv PyBullet smoke action failed IK/FK validation")
        if not all(np.isfinite(item["rgb_standard_deviation"]) for item in cameras.values()):
            raise RuntimeError("a camera produced a non-finite image statistic")
        if gui and hold_seconds <= 0.0:
            print("GUI remains open; press Ctrl+C to exit.")
            while True:
                world.step_physics(1)
                time.sleep(1.0 / config.physics.sim_hz)
        if hold_seconds > 0.0:
            steps = round(hold_seconds * config.physics.sim_hz)
            for _ in range(steps):
                world.step_physics(1)
                if gui:
                    time.sleep(1.0 / config.physics.sim_hz)
        return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gui", action="store_true", help="open the PyBullet GUI")
    parser.add_argument(
        "--asset-root",
        default=None,
        help="optional model root; the audited packaged LOD is used by default",
    )
    parser.add_argument(
        "--hold-seconds",
        type=float,
        default=0.0,
        help="hold the final pose for this duration; GUI without a duration stays open",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = _parse_args()
    with contextlib.suppress(KeyboardInterrupt):
        run(gui=arguments.gui, asset_root=arguments.asset_root, hold_seconds=arguments.hold_seconds)
