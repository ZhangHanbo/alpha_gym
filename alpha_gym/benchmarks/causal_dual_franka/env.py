"""Gym-like causal dual-Franka environment with real PyBullet contacts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import asdict
from typing import Any

import numpy as np

from alpha_gym.benchmarks.causal_dual_franka.programs import MoveBlockTask
from alpha_gym.benchmarks.causal_dual_franka.scene import (
    CausalSceneSpec,
    make_scene_spec,
)
from alpha_gym.simulations.pybullet.action import ACTION_CONTRACT
from alpha_gym.simulations.pybullet.config import DualFrankaConfig
from alpha_gym.simulations.pybullet.grasp import GraspEvidence, GraspTracker
from alpha_gym.simulations.pybullet.supervisor import DualFrankaSupervisor
from alpha_gym.simulations.pybullet.world import DualFrankaWorld
from alpha_gym.simulations.runtime_v2 import (
    ActionCommand,
    CameraFrame,
    Contact,
    EntityState,
    RobotState,
    StepResult,
)


class CausalDualFrankaEnv:
    """A deterministic nine-block tabletop environment for one causal program."""

    def __init__(
        self,
        *,
        scene: CausalSceneSpec | None = None,
        config: DualFrankaConfig | None = None,
        gui: bool = False,
    ) -> None:
        self.scene = scene or make_scene_spec(0)
        self.scene_spec_v2 = self.scene.to_scene_spec()
        self.world = DualFrankaWorld.from_scene_spec(
            self.scene_spec_v2,
            config=config,
            gui=gui,
            visual_domain=self.scene.domain,
        )
        self.config = self.world.config
        self.supervisor = DualFrankaSupervisor(self.world)
        self.grasps = GraspTracker(self.world)
        self.task: MoveBlockTask | None = None
        self.event_log: list[dict[str, Any]] = []
        self._last_evidence: dict[str, GraspEvidence] = {}
        self._initial_object_poses: dict[str, np.ndarray] = {}
        self._minimum_forbidden_distance_m = 0.0
        self._step_listeners: list[Callable[[StepResult], None]] = []

    @property
    def robot_names(self) -> tuple[str, ...]:
        return self.world.robot_names

    @property
    def entity_names(self) -> tuple[str, ...]:
        return self.world.entity_names

    def robot_state(self, name: str) -> RobotState:
        return self.world.robot_state(name)

    def entity_state(self, name: str) -> EntityState:
        return self.world.entity_state(name)

    def contacts(self) -> tuple[Contact, ...]:
        return self.world.contacts()

    def set_task(self, task: MoveBlockTask) -> None:
        if task.object_name not in self.world.object_names:
            raise KeyError(task.object_name)
        self.task = task

    def begin_segment(self, task: MoveBlockTask) -> None:
        """Set the active task and freeze a per-segment collateral baseline."""

        self.set_task(task)
        self._initial_object_poses = {
            name: self.world.entity_state(name).pose_wxyz.copy() for name in self.world.object_names
        }

    def add_step_listener(self, listener: Callable[[StepResult], None]) -> None:
        if listener in self._step_listeners:
            raise ValueError("step listener is already registered")
        self._step_listeners.append(listener)

    def remove_step_listener(self, listener: Callable[[StepResult], None]) -> None:
        self._step_listeners.remove(listener)

    def set_allowed_contact(self, robot_name: str, enabled: bool) -> None:
        object_name = self.task.object_name if enabled and self.task is not None else None
        self.supervisor.set_allowed_contact(robot_name, object_name)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if options:
            unknown = sorted(set(options) - {"task"})
            if unknown:
                raise ValueError(f"unsupported reset options: {unknown}")
            task = options.get("task")
            if task is not None:
                if not isinstance(task, MoveBlockTask):
                    raise TypeError("reset option 'task' must be a MoveBlockTask")
                self.set_task(task)
        if seed is not None and int(seed) != self.scene.seed:
            raise ValueError(
                "this environment owns an immutable scene; construct a new scene for a different seed"
            )
        self.event_log.clear()
        self._minimum_forbidden_distance_m = 0.0
        self.grasps.reset()
        self.supervisor.set_allowed_contact("left", None)
        self.supervisor.set_allowed_contact("right", None)
        observation = self.world.reset(seed=self.scene.seed)
        self._initial_object_poses = {
            name: state.pose_wxyz.copy() for name, state in observation["objects"].items()
        }
        self.event_log.append(
            {
                "type": "reset",
                "control_step": self.world.control_step,
                "scene_sha256": self.scene.sha256,
            }
        )
        return self.observation()

    def _success(self) -> bool:
        if self.task is None:
            return False
        return self.task_succeeded(self.task)

    def task_succeeded(self, task: MoveBlockTask) -> bool:
        """Evaluate a placement without changing the active task or stepping physics."""

        state = self.world.entity_state(task.object_name)
        position = state.pose_wxyz[:3]
        target = task.target_position
        tolerance = float(task.target_tolerance_m)
        return bool(
            abs(position[0] - target[0]) <= tolerance
            and abs(position[1] - target[1]) <= tolerance
            and position[2] <= target[2] + 0.025
            and np.linalg.norm(state.linear_velocity) <= 0.08
        )

    def _collateral_motion(self) -> dict[str, float]:
        if not self._initial_object_poses:
            return {}
        target_name = self.task.object_name if self.task is not None else None
        return {
            name: float(np.linalg.norm(self.world.entity_state(name).pose_wxyz[:3] - pose[:3]))
            for name, pose in self._initial_object_poses.items()
            if name != target_name
        }

    def collateral_motion(self) -> dict[str, float]:
        """Displacement of every non-target object from the segment baseline."""

        return self._collateral_motion()

    def observation(self, *, render: bool = False) -> dict[str, Any]:
        debug = self.world.observe()
        policy: dict[str, Any] = {
            "proprio": np.concatenate(
                [debug["robots"][name].ee_pose_wxyz[:3] for name in self.world.robot_names]
                + [np.asarray([debug["robots"][name].gripper_width_m]) for name in self.world.robot_names]
            ).astype(np.float32),
            "language": self.task.instruction if self.task is not None else "",
        }
        if render:
            policy["images"] = {name: self.world.render(name).rgb for name in self.world.CAMERA_NAMES}
        return {"policy": policy, "debug": debug}

    def step(self, command: ActionCommand | np.ndarray) -> StepResult:
        supervisor_result = self.supervisor.step(command)
        return self._finish_step(supervisor_result)

    def step_joint_targets(
        self,
        targets: dict[str, np.ndarray],
        target_widths: dict[str, float],
        *,
        rate_scale: float = 1.0,
    ) -> StepResult:
        """Execute a named joint waypoint through the central supervisor."""

        supervisor_result = self.supervisor.step_joint_targets(
            targets,
            target_widths,
            rate_scale=rate_scale,
        )
        return self._finish_step(supervisor_result)

    def _finish_step(self, supervisor_result) -> StepResult:
        if self.task is not None:
            for robot_name in self.world.robot_names:
                self._last_evidence[robot_name] = self.grasps.update(robot_name, self.task.object_name)
        success = self._success()
        truncated = self.world.control_step >= self.config.max_control_steps
        actual_findings = self.supervisor.collision_findings()
        minimum_forbidden_distance_m = min(
            (finding.distance_m for finding in actual_findings),
            default=0.0,
        )
        self._minimum_forbidden_distance_m = min(
            self._minimum_forbidden_distance_m,
            minimum_forbidden_distance_m,
        )
        info = {
            "success": success,
            "supervisor": asdict(supervisor_result),
            "grasp": {name: asdict(value) for name, value in self._last_evidence.items()},
            "collateral_motion_m": self.collateral_motion(),
            "control_step": self.world.control_step,
            "minimum_forbidden_distance_m": minimum_forbidden_distance_m,
        }
        self.event_log.append(
            {
                "type": "control",
                "control_step": self.world.control_step,
                "requested_action": supervisor_result.requested_action.tolist(),
                "executed_action": supervisor_result.executed_action.tolist(),
                "executed_scale": supervisor_result.executed_scale,
                "safety_codes": [event.code for event in supervisor_result.safety_events],
                "grasp_states": {name: evidence.state for name, evidence in self._last_evidence.items()},
                "success": success,
                "minimum_forbidden_distance_m": minimum_forbidden_distance_m,
            }
        )
        result = StepResult(
            observation=self.observation(),
            reward=1.0 if success else 0.0,
            terminated=success,
            truncated=truncated,
            info=info,
        )
        for listener in tuple(self._step_listeners):
            listener(result)
        return result

    @property
    def manifest(self) -> dict[str, Any]:
        scene_spec_payload = self.scene_spec_v2.to_dict()
        scene_spec_encoded = json.dumps(
            scene_spec_payload, sort_keys=True, separators=(",", ":")
        )
        payload = {
            "benchmark": "causal_pybullet_dual_franka_v1",
            "action_contract": ACTION_CONTRACT,
            "scene": self.scene.to_dict(),
            "scene_spec_v2": scene_spec_payload,
            "scene_spec_v2_sha256": hashlib.sha256(
                scene_spec_encoded.encode("utf-8")
            ).hexdigest(),
            "scene_sha256": self.scene.sha256,
            "config": self.config.to_dict(),
            "pybullet_api_version": int(self.world.p.getAPIVersion()),
            "camera_models": {
                "base_0_rgb": {
                    "projection": "pinhole",
                    "calibration": "fixed_world_overhead_v1",
                },
                "left_wrist_0_rgb": {
                    "projection": "equidistant_fisheye",
                    "calibration": "umi_observable_domain_approx_v1",
                },
                "right_wrist_0_rgb": {
                    "projection": "equidistant_fisheye",
                    "calibration": "umi_observable_domain_approx_v1",
                },
            },
            "constraints": {
                "count": int(self.world.p.getNumConstraints(physicsClientId=self.world.client)),
                "finger_gear_ids": [
                    int(self.world.robots[name].gear_constraint_id) for name in self.world.robot_names
                ],
                "object_attachment_constraints": 0,
            },
            "robots": {
                name: {
                    "urdf_sha256": robot.model_sha256,
                    "joint_names": list(robot.joint_index),
                    "link_names": list(robot.link_index),
                }
                for name, robot in self.world.robots.items()
            },
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        payload["manifest_sha256"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        return payload

    @property
    def minimum_forbidden_distance_m(self) -> float:
        """Worst actual non-exempt collision distance observed this episode."""

        return float(self._minimum_forbidden_distance_m)

    def render(self, camera: str = "base_0_rgb") -> CameraFrame:
        return self.world.render(camera)

    def get_state(self) -> dict[str, Any]:
        return {
            "world": self.world.get_state(),
            "minimum_forbidden_distance_m": float(self._minimum_forbidden_distance_m),
            "initial_object_poses": {
                name: pose.copy() for name, pose in self._initial_object_poses.items()
            },
        }

    def set_state(self, state: Mapping[str, Any]) -> None:
        world_state = state.get("world")
        if not isinstance(world_state, dict):
            raise ValueError("runtime state is missing a world snapshot")
        self.world.set_state(world_state)
        self._minimum_forbidden_distance_m = float(
            state.get("minimum_forbidden_distance_m", 0.0)
        )
        raw_poses = state.get("initial_object_poses", {})
        if not isinstance(raw_poses, Mapping):
            raise ValueError("initial_object_poses must be a mapping")
        self._initial_object_poses = {
            str(name): np.asarray(pose, dtype=np.float64).reshape(7).copy()
            for name, pose in raw_poses.items()
        }

    def close(self) -> None:
        self.world.close()

    def __enter__(self):
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


__all__ = ["CausalDualFrankaEnv"]
