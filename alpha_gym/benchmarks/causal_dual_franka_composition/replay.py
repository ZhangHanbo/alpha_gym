"""Replay recorded actuator commands without expert actions or state injection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv
from alpha_gym.benchmarks.causal_dual_franka.programs import MoveBlockTask
from alpha_gym.benchmarks.causal_dual_franka_composition.dataset import _implementation_contract
from alpha_gym.benchmarks.causal_dual_franka_composition.format import read_jsonl, sha256_file
from alpha_gym.benchmarks.causal_dual_franka_composition.npz import CachedNpzArchive
from alpha_gym.benchmarks.causal_dual_franka_composition.render import _scene_from_row
from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import (
    ROLLOUT_RECIPE,
    _sample_initial_configuration,
    composition_sim_config,
)
from alpha_gym.simulations.runtime_v2 import ActionCommand


def replay_episode_commands(root: Path, episode: dict[str, Any]) -> dict[str, Any]:
    """Reinitialize the frozen scene, then run only the recorded 18D commands.

    This is a development replay diagnostic, separate from learned-policy
    evaluation. Task/contact boundary events are audit metadata, never policy
    inputs. No object or robot state is restored after initialization.
    """
    root = root.resolve()
    frozen = json.loads((root / "protocol.json").read_text())["implementation_contract"]
    current = _implementation_contract()
    for key in ("source_bundle_sha256", "simulator_configuration_sha256", "loaded_dependencies", "renderer"):
        if frozen.get(key) != current[key]:
            raise ValueError(f"replay producer identity changed: {key}")
    path = root / episode["trajectory"]
    if sha256_file(path) != episode["trajectory_sha256"]:
        raise ValueError("trajectory bytes changed before replay")
    scene = _scene_from_row(episode)
    trajectory = CachedNpzArchive(path)
    required = {
        "task_boundary_step",
        "task_boundary_json",
        "allowed_contact_object",
        "finger_qpos",
        "finger_qvel",
    }
    if not required <= set(trajectory):
        raise ValueError("trajectory lacks exact discrete runtime boundary events; regenerate fixture")
    task_events: dict[int, list[dict[str, Any]]] = {}
    for step, payload in zip(trajectory["task_boundary_step"], trajectory["task_boundary_json"], strict=True):
        task_events.setdefault(int(step), []).append(json.loads(str(payload)))
    actions = trajectory["executed_action"]
    maximum_q_error = maximum_object_error = maximum_command_error = 0.0
    maximum_finger_error = maximum_object_pose_error = 0.0
    first_divergence = None
    success_at_boundaries = []
    safety_steps = []
    boundaries = {
        int(row["action_end"]): row
        for shard in sorted(root.glob("shards/shard_*"))
        for row in read_jsonl(shard / "segment_labels.jsonl")
        if row["episode_id"] == episode["episode_id"]
    }
    try:
        with CausalDualFrankaEnv(scene=scene.runtime_scene, config=composition_sim_config()) as env:
            env.reset()
            if episode["rollout_recipe"] == ROLLOUT_RECIPE:
                _sample_initial_configuration(env, scene_seed=scene.seed)
            for index, values in enumerate(actions):
                for payload in task_events.get(env.world.control_step, []):
                    payload["target_position"] = np.asarray(payload["target_position"], dtype=np.float64)
                    env.begin_segment(MoveBlockTask(**payload))
                for name, allowed in zip(
                    env.robot_names, trajectory["allowed_contact_object"][index], strict=True
                ):
                    env.supervisor.set_allowed_contact(name, str(allowed) or None)
                result = env.step(
                    ActionCommand(values.copy(), str(trajectory["executed_action_contract"][index]), "joint")
                )
                actual = np.asarray(result.info["supervisor"]["motor_command"])
                command_error = float(np.max(np.abs(actual - values)))
                q = np.asarray([env.world.robots[name].arm_qpos() for name in env.robot_names])
                objects = np.asarray(
                    [env.world.entity_state(name).pose_wxyz for name in env.world.object_names]
                )
                q_error = float(np.max(np.abs(q - trajectory["arm_qpos"][index + 1])))
                object_error = float(
                    np.max(np.abs(objects[:, :3] - trajectory["object_pose_wxyz"][index + 1, :, :3]))
                )
                object_pose_error = float(np.max(np.abs(objects - trajectory["object_pose_wxyz"][index + 1])))
                fingers = np.asarray(
                    [
                        [
                            state[0]
                            for state in env.world.p.getJointStates(
                                env.world.robots[name].body_id,
                                env.world.robots[name].finger_joint_ids,
                                physicsClientId=env.world.client,
                            )
                        ]
                        for name in env.robot_names
                    ]
                )
                finger_error = float(np.max(np.abs(fingers - trajectory["finger_qpos"][index + 1])))
                maximum_q_error = max(maximum_q_error, q_error)
                maximum_object_error = max(maximum_object_error, object_error)
                maximum_command_error = max(maximum_command_error, command_error)
                maximum_finger_error = max(maximum_finger_error, finger_error)
                maximum_object_pose_error = max(maximum_object_pose_error, object_pose_error)
                if first_divergence is None and (
                    q_error > 1e-12
                    or object_pose_error > 1e-12
                    or finger_error > 1e-12
                    or command_error > 1e-10
                ):
                    first_divergence = {
                        "action": index,
                        "q_error_rad": q_error,
                        "object_position_error_m": object_error,
                        "command_error": command_error,
                        "finger_qpos_error_m": finger_error,
                        "object_pose_error": object_pose_error,
                    }
                if result.info["safety_violation"]:
                    safety_steps.append(index)
                    break
                if index + 1 in boundaries:
                    success_at_boundaries.append({"action_end": index + 1, "success": bool(env._success())})
            passed = (
                first_divergence is None
                and not safety_steps
                and len(success_at_boundaries) == len(boundaries)
                and all(row["success"] for row in success_at_boundaries)
            )
            return {
                "status": "PASS" if passed else "FAIL",
                "episode_id": episode["episode_id"],
                "profile": "historical_composition_1um_0.5um_20000",
                "actions": len(actions),
                "maximum_q_error_rad": maximum_q_error,
                "maximum_object_position_error_m": maximum_object_error,
                "maximum_command_error": maximum_command_error,
                "maximum_finger_qpos_error_m": maximum_finger_error,
                "maximum_object_pose_error": maximum_object_pose_error,
                "state_precision_contract": "native_float64_individual_fingers_no_quantized_state",
                "first_divergence": first_divergence,
                "safety_steps": safety_steps,
                "segment_boundaries": success_at_boundaries,
                "state_injection_after_initialization": False,
            }
    finally:
        trajectory.close()
