"""Gym-like dual-Franka pick-and-place environment with real PyBullet contacts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import asdict
from typing import Any

import numpy as np

from alpha_gym.benchmarks.franka_dual_pnp.programs import MoveBlockTask
from alpha_gym.benchmarks.franka_dual_pnp.scene import (
    COLOR_NAMES,
    FrankaSceneSpec,
    make_scene_spec,
)
from alpha_gym.benchmarks.placement import PlacementCriteria, PlacementTracker, placement_checks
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


class EpisodeBoundaryError(RuntimeError):
    """The episode must be reset before another physical action."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class FrankaDualPnPEnv:
    """A deterministic nine-block tabletop environment for one placement task."""

    def __init__(
        self,
        *,
        scene: FrankaSceneSpec | None = None,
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
        self._safety_failed = False
        self._step_listeners: list[Callable[[StepResult], None]] = []
        self.supervisor.physics_observers.append(self._observe_grasps)
        self.placement = PlacementTracker(
            PlacementCriteria(
                height_tolerance_m=self.config.placement_height_tolerance_m,
                max_linear_speed_m_s=self.config.placement_linear_speed_m_s,
                max_angular_speed_rad_s=self.config.placement_angular_speed_rad_s,
                stable_steps=self.config.placement_stable_steps,
            )
        )

    @property
    def robot_names(self) -> tuple[str, ...]:
        return self.world.robot_names

    @property
    def entity_names(self) -> tuple[str, ...]:
        return self.world.entity_names

    def robot_state(self, name: str) -> RobotState:
        return self.world.robot_state(name)

    def check_pose_path(
        self, arm, position, orientation_wxyz=None, *, start_pose_wxyz=None, other_pose_wxyz=None
    ):
        """Check the straight joint segment between two IK configurations without stepping."""
        if arm not in self.world.robots:
            return {"feasible": False, "reason": "unknown_arm"}
        robot = self.world.robots[arm]
        initial = np.asarray(
            robot.ee_pose_wxyz() if start_pose_wxyz is None else start_pose_wxyz, dtype=float
        )
        position = np.asarray(position, dtype=float)
        orientation = initial[3:] if orientation_wxyz is None else np.asarray(orientation_wxyz, dtype=float)
        if initial.shape != (7,) or position.shape != (3,) or orientation.shape != (4,):
            raise ValueError("Expected a world pose with a WXYZ quaternion")
        if not np.isfinite(np.r_[initial, position, orientation]).all() or not (
            np.linalg.norm(initial[3:]) > 0 and np.linalg.norm(orientation) > 0
        ):
            raise ValueError("Expected a finite world pose with a nonzero WXYZ quaternion")
        solution = robot.solve_ik(position, orientation / np.linalg.norm(orientation), local_only=True)
        if not solution.valid:
            return {"feasible": False, "reason": "inverse_kinematics_unavailable"}
        start = {name: runtime.arm_qpos() for name, runtime in self.world.robots.items()}
        if start_pose_wxyz is not None:
            initial_solution = robot.solve_ik(
                initial[:3], initial[3:] / np.linalg.norm(initial[3:]), local_only=True
            )
            if not initial_solution.valid:
                return {"feasible": False, "reason": "start_inverse_kinematics_unavailable"}
            start[arm] = initial_solution.qpos
        if other_pose_wxyz is not None:
            other_pose = np.asarray(other_pose_wxyz, dtype=float)
            if (
                other_pose.shape != (7,)
                or not np.isfinite(other_pose).all()
                or not np.linalg.norm(other_pose[3:])
            ):
                raise ValueError("Expected a finite idle-arm world pose with a nonzero WXYZ quaternion")
            (other_arm,) = (name for name in start if name != arm)
            other = self.world.robots[other_arm]
            other_solution = other.solve_ik(
                other_pose[:3],
                other_pose[3:] / np.linalg.norm(other_pose[3:]),
                local_only=True,
            )
            if not other_solution.valid:
                return {"feasible": False, "reason": "idle_arm_inverse_kinematics_unavailable"}
            start[other_arm] = other_solution.qpos
        safe, findings = self.supervisor.trajectory_is_safe(start, {**start, arm: solution.qpos})
        if not safe:
            return {"feasible": False, "reason": findings[0].code if findings else "collision_risk"}
        return {
            "feasible": True,
            "frame": "world",
            "goal": position.tolist(),
            "joint_target": solution.qpos.tolist(),
        }

    def reset_task_geometry(self):
        """Read a transfer task before its first control tick."""
        if self.task is None or not self.task.requires_handover or self.world.control_step:
            raise ValueError("Reset transfer geometry is available only for a fresh cross-table task")
        task = self.task
        giver, receiver = ("left", "right") if task.source_id == 0 else ("right", "left")
        return {
            "object_name": task.object_name,
            "object_pose_wxyz": self.world.entity_state(task.object_name).pose_wxyz.tolist(),
            "object_size_m": 2 * self.scene.half_extents_m[task.physical_object_id],
            "target_position": task.target_position.tolist(),
            "giver": giver,
            "receiver": receiver,
        }

    def simulation_geometry(self) -> dict[str, Any]:
        """Select compact simulator state for geometric planning at the current tick."""
        task = self.task
        config = self.config
        block_states = {
            name: {
                "poseWxyz": self.entity_state(name).pose_wxyz,
                "sizeM": 2 * size,
                "color": COLOR_NAMES[color],
            }
            for name, size, color in zip(
                self.entity_names, self.scene.half_extents_m, self.scene.colors, strict=True
            )
        }
        geometry: dict[str, Any] = {
            "frame": "world",
            "controlDtS": 1 / config.physics.control_hz,
            "table": {
                "centerXY": config.table_center[:2],
                "halfExtentsXY": config.table_half_extents[:2],
                "surfaceZM": config.table_center[2] + config.table_half_extents[2],
            },
            "objects": block_states,
        }
        if task is not None:
            geometry["goal"] = {
                "object": task.object_name,
                "targetPositionM": task.target_position,
                "targetToleranceM": task.target_tolerance_m,
                "requiresHandover": task.requires_handover,
            }
        return geometry

    def entity_state(self, name: str) -> EntityState:
        return self.world.entity_state(name)

    def contacts(self) -> tuple[Contact, ...]:
        return self.world.contacts()

    def set_task(self, task: MoveBlockTask) -> None:
        if task.object_name not in self.world.object_names:
            raise KeyError(task.object_name)
        self.task = task
        self.placement.reset()
        self.supervisor.collisions.handover_contact_object = None
        self.supervisor.collisions.payload_carriers.clear()
        # The task contact policy is identical for experts and learned policies.
        for name in self.robot_names:
            self.supervisor.set_allowed_contact(name, task.object_name)
        self.event_log.append(
            {
                "type": "task_boundary",
                "control_step": self.world.control_step,
                "task": {**asdict(task), "target_position": task.target_position.tolist()},
            }
        )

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
        self._safety_failed = False
        self.placement.reset()
        self.grasps.reset()
        self._last_evidence.clear()
        self.supervisor.collisions.handover_contact_object = None
        self.supervisor.collisions.payload_carriers.clear()
        for name in self.robot_names:
            self.supervisor.set_allowed_contact(name, self.task.object_name if self.task else None)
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

    def object_contact_forces(self) -> tuple[np.ndarray, np.ndarray]:
        support = np.zeros(len(self.world.object_names))
        robot_force = np.zeros(len(self.world.object_names))
        robots = {r.body_id for r in self.world.robots.values()}
        for i, name in enumerate(self.world.object_names):
            body = self.world.object_body_id(name)
            for point in self.world.p.getContactPoints(bodyA=body, physicsClientId=self.world.client):
                other, force = int(point[2]), max(0.0, float(point[9]))
                if other == self.world.table_id:
                    support[i] += force
                if other in robots:
                    robot_force[i] += force
        return support, robot_force

    def _placement_checks(self, task: MoveBlockTask | None) -> dict[str, bool]:
        if task is None:
            return {}
        state = self.world.entity_state(task.object_name)
        support, robot_force = self.object_contact_forces()
        index = self.world.object_names.index(task.object_name)
        return placement_checks(
            pose=state.pose_wxyz,
            linear_velocity=state.linear_velocity,
            angular_velocity=state.angular_velocity,
            half_extent_m=self.scene.half_extents_m[index],
            target=task.target_position,
            xy_tolerance_m=task.target_tolerance_m,
            support_force_n=float(support[index]),
            robot_contact_force_n=float(robot_force[index]),
            criteria=self.placement.criteria,
        )

    def task_succeeded(self, task: MoveBlockTask) -> bool:
        """Check the current physical placement without updating task progress."""

        return not self._safety_failed and all(self._placement_checks(task).values())

    def _success(self) -> bool:
        return (
            self.task is not None
            and self.placement.success
            and self.task_succeeded(self.task)
            and max(self.collateral_motion().values(), default=0.0) <= 0.015
        )

    def _check_episode_boundary(self) -> None:
        if self._safety_failed:
            raise EpisodeBoundaryError("SAFETY_VIOLATION")
        if self.config.terminate_on_success and self._success():
            raise EpisodeBoundaryError("EPISODE_COMPLETE")
        if self.world.control_step >= self.config.max_control_steps:
            raise EpisodeBoundaryError("TIME_LIMIT")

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
                [
                    np.r_[debug["robots"][name].qpos, debug["robots"][name].gripper_width_m]
                    for name in self.world.robot_names
                ]
            ).astype(np.float32),
            "language": self.task.instruction if self.task is not None else "",
        }
        if render:
            policy["images"] = {name: self.world.render(name).rgb for name in self.world.CAMERA_NAMES}
        return {"policy": policy, "debug": debug}

    def step(self, command: ActionCommand | np.ndarray) -> StepResult:
        self._check_episode_boundary()
        supervisor_result = self.supervisor.step(command)
        return self._finish_step(supervisor_result)

    def step_joint_targets(
        self,
        targets: dict[str, np.ndarray],
        target_widths: dict[str, float],
        *,
        rate_scale: float = 1.0,
        forces: dict[str, float] | None = None,
    ) -> StepResult:
        """Execute a named joint waypoint through the central supervisor."""

        self._check_episode_boundary()
        supervisor_result = self.supervisor.step_joint_targets(
            targets,
            target_widths,
            rate_scale=rate_scale,
            forces=forces,
        )
        return self._finish_step(supervisor_result)

    def _observe_grasps(self) -> None:
        if self.task is not None:
            for robot_name in self.world.robot_names:
                self._last_evidence[robot_name] = self.grasps.update(robot_name, self.task.object_name)
        self._update_handover_contact_state()

    def _observe_allowed_object_grasps(self) -> None:
        """Track grasps and handovers when multiple objects permit contact."""

        monitor = self.supervisor.collisions
        previous_carriers = monitor.payload_carriers.copy()
        monitor.payload_carriers.clear()
        for name in self.robot_names:
            robot = self.world.robots[name]
            force_by_object: dict[str, float] = {}
            for point in self.world.p.getContactPoints(
                bodyA=robot.body_id, physicsClientId=self.world.client
            ):
                other = self.world.body_name(int(point[2]))
                if (
                    other in monitor.allowed_contact_objects[name]
                    and int(point[3]) in robot.fingertip_link_ids
                ):
                    force_by_object[other] = force_by_object.get(other, 0.0) + max(float(point[9]), 0.0)
            object_name = (
                max(force_by_object, key=lambda value: force_by_object[value]) if force_by_object else None
            )
            evidence = self.grasps.update(name, object_name)
            self._last_evidence[name] = evidence
            if (
                object_name is not None
                and evidence.opposing_contact_normals
                and (evidence.state == "STABLE" or previous_carriers.get(object_name) == name)
            ):
                monitor.payload_carriers[object_name] = name
        previous = monitor.handover_contact_object
        if previous is not None and all(
            monitor.contact_is_allowed(name, previous) for name in self.robot_names
        ):
            left, right = (self.world.robots[name] for name in self.robot_names)
            if self.world.p.getClosestPoints(
                left.body_id,
                right.body_id,
                distance=self.config.min_safe_distance_m,
                physicsClientId=self.world.client,
            ):
                return
        monitor.handover_contact_object = None
        for donor, peer_name in (("left", "right"), ("right", "left")):
            evidence = self._last_evidence[donor]
            if (
                evidence.state != "STABLE"
                or not evidence.opposing_contact_normals
                or evidence.object_name is None
            ):
                continue
            peer = self.world.robots[peer_name]
            points = self.world.p.getClosestPoints(
                peer.body_id,
                self.world.object_body_id(evidence.object_name),
                distance=self.config.warning_distance_m,
                physicsClientId=self.world.client,
            )
            if any(int(point[3]) in peer.fingertip_link_ids for point in points):
                monitor.handover_contact_object = evidence.object_name
                return

    def _update_handover_contact_state(self) -> None:
        """Infer load-transfer proximity from contacts, never expert phases.

        A donor must have a stable opposing grasp. The other hand must have a
        fingertip inside the existing warning envelope of that same object.
        Permissions alone and a distant peer retain ordinary clearance. An
        observed transfer remains active through transient contact changes
        until the arms separate, the task changes, or the episode resets.
        """
        monitor = self.supervisor.collisions
        previous_handover = monitor.handover_contact_object
        previous_carriers = monitor.payload_carriers.copy()
        monitor.handover_contact_object = None
        monitor.payload_carriers.clear()
        if self.task is None:
            return
        target = self.task.object_name
        permissions = self.supervisor.allowed_contact_object
        stable = [
            evidence
            for name, evidence in self._last_evidence.items()
            if permissions[name] == target
            and evidence.state == "STABLE"
            and evidence.opposing_contact_normals
        ]
        if stable:
            # The measured load-bearing grasp defines the payload's local
            # transform for collision forecasts only. Real execution still
            # uses contacts; no object constraint/pose write is introduced.
            carrier = max(stable, key=lambda evidence: (evidence.normal_force_n, evidence.robot))
            monitor.payload_carriers[target] = carrier.robot
        elif target in previous_carriers:
            previous_carrier = previous_carriers[target]
            evidence = self._last_evidence.get(previous_carrier)
            if (
                evidence is not None
                and permissions[previous_carrier] == target
                and evidence.opposing_contact_normals
                and evidence.normal_force_n > 0
            ):
                # A one-substep unilateral contact resets the tracker's 24
                # sample counter. Reacquired opposing contacts still carry
                # the same physical block before STABLE is reached again.
                monitor.payload_carriers[target] = previous_carrier
        if any(permissions[name] != target for name in self.robot_names):
            return
        if previous_handover == target:
            left, right = (self.world.robots[name] for name in ("left", "right"))
            if self.world.p.getClosestPoints(
                left.body_id,
                right.body_id,
                distance=self.config.min_safe_distance_m,
                physicsClientId=self.world.client,
            ):
                # Keep the transfer envelope during measured withdrawal;
                # restore 6 mm once the two physical arms actually clear it.
                monitor.handover_contact_object = target
                return
        for donor, receiver in (("left", "right"), ("right", "left")):
            evidence = self._last_evidence.get(donor)
            if evidence is None or evidence.state != "STABLE" or not evidence.opposing_contact_normals:
                continue
            peer = self.world.robots[receiver]
            near = self.world.p.getClosestPoints(
                peer.body_id,
                self.world.object_body_id(target),
                distance=self.config.warning_distance_m,
                physicsClientId=self.world.client,
            )
            if any(int(point[3]) in peer.fingertip_link_ids for point in near):
                monitor.handover_contact_object = target
                return

    def _finish_step(self, supervisor_result) -> StepResult:
        self._safety_failed |= supervisor_result.contact_metrics["violating_physics_steps"] > 0
        self.placement.update(self.world.control_step, self._placement_checks(self.task))
        success = self._success()
        truncated = self.world.control_step >= self.config.max_control_steps
        minimum_forbidden_distance_m = supervisor_result.contact_metrics["minimum_forbidden_distance_m"]
        self._minimum_forbidden_distance_m = min(
            self._minimum_forbidden_distance_m,
            minimum_forbidden_distance_m,
        )
        info = {
            "success": success,
            "safety_violation": self._safety_failed,
            "placement": self.placement.report(),
            "contact_metrics": supervisor_result.contact_metrics,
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
                "action_contract": supervisor_result.action_contract,
                "motor_command": supervisor_result.motor_command.tolist(),
                "motor_contract": supervisor_result.motor_contract,
                "contact_metrics": supervisor_result.contact_metrics,
                "safety_codes": [event.code for event in supervisor_result.safety_events],
                "grasp_states": {name: evidence.state for name, evidence in self._last_evidence.items()},
                "success": success,
                "minimum_forbidden_distance_m": minimum_forbidden_distance_m,
            }
        )
        result = StepResult(
            observation=self.observation(),
            reward=1.0 if success else 0.0,
            terminated=(success and self.config.terminate_on_success) or self._safety_failed,
            truncated=truncated,
            info=info,
        )
        for listener in tuple(self._step_listeners):
            listener(result)
        return result

    @property
    def manifest(self) -> dict[str, Any]:
        scene_spec_payload = self.scene_spec_v2.to_dict()
        scene_spec_encoded = json.dumps(scene_spec_payload, sort_keys=True, separators=(",", ":"))
        payload = {
            "benchmark": "franka_dual_pnp_v1",
            "action_contract": ACTION_CONTRACT,
            "scene": self.scene.to_dict(),
            "scene_spec_v2": scene_spec_payload,
            "scene_spec_v2_sha256": hashlib.sha256(scene_spec_encoded.encode("utf-8")).hexdigest(),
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

    def render_view(self, pan_x: float, pan_y: float, zoom: float) -> CameraFrame:
        return self.world.render_view(pan_x, pan_y, zoom)

    def get_state(self) -> dict[str, Any]:
        return {
            "world": self.world.get_state(),
            "safety_failed": self._safety_failed,
            "grasps": self.grasps.get_state(),
            "handover_contact_object": self.supervisor.collisions.handover_contact_object,
            "payload_carriers": self.supervisor.collisions.payload_carriers.copy(),
            "placement": {
                "last_step": self.placement.last_step,
                "stable_count": self.placement.stable_count,
                "checks": self.placement.checks.copy(),
            },
            "minimum_forbidden_distance_m": float(self._minimum_forbidden_distance_m),
            "initial_object_poses": {name: pose.copy() for name, pose in self._initial_object_poses.items()},
        }

    def set_state(self, state: Mapping[str, Any]) -> None:
        world_state = state.get("world")
        if not isinstance(world_state, dict):
            raise ValueError("runtime state is missing a world snapshot")
        self.world.set_state(world_state)
        self._safety_failed = bool(state.get("safety_failed", False))
        self.grasps.reset()
        if "grasps" in state:
            self.grasps.set_state(state["grasps"])
        self._last_evidence.clear()
        self.supervisor.collisions.handover_contact_object = state.get("handover_contact_object")
        self.supervisor.collisions.payload_carriers = dict(state.get("payload_carriers", {}))
        placement = state.get("placement", {})
        self.placement.last_step = int(placement.get("last_step", -1))
        self.placement.stable_count = int(placement.get("stable_count", 0))
        self.placement.checks = dict(placement.get("checks", {}))
        self._minimum_forbidden_distance_m = float(state.get("minimum_forbidden_distance_m", 0.0))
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


__all__ = ["FrankaDualPnPEnv"]
