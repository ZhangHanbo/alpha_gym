"""Autonomous full-program runtime: physical progress, no demonstration cursor."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv
from alpha_gym.benchmarks.causal_dual_franka.env import EpisodeBoundaryError
from alpha_gym.benchmarks.causal_dual_franka_composition.legacy_schema import ProgramSpec
from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import (
    _sample_initial_configuration,
    composition_sim_config,
)
from alpha_gym.benchmarks.causal_dual_franka_composition.scene import CompositionSceneSpec, move_task
from alpha_gym.benchmarks.placement import PlacementCriteria, PlacementTracker, placement_checks
from alpha_gym.simulations.controllers import JOINT_POSITION, JOINT_VELOCITY
from alpha_gym.simulations.pybullet.config import DualFrankaConfig
from alpha_gym.simulations.runtime_v2 import ActionCommand, StepResult


def clause_candidates(scene: CompositionSceneSpec, program: ProgramSpec) -> list[tuple[int, ...]]:
    result = []
    for clause in program.clauses:
        if clause.family in {"color", "any_color"}:
            indices = np.flatnonzero(np.asarray(scene.legacy_colors) == int(clause.selector))
        elif clause.family == "source":
            indices = np.flatnonzero(np.asarray(scene.initial_sources) == int(clause.selector))
        else:
            order = np.argsort(-np.asarray(scene.half_extents_m))
            assert clause.count is not None
            indices = order[: clause.count] if clause.selector == "largest" else order[::-1][: clause.count]
        result.append(tuple(int(index) for index in indices))
    flat = [index for indices in result for index in indices]
    if len(flat) != len(set(flat)):
        raise ValueError("program selects overlapping objects across clauses")
    return result


class ProgramProgress:
    """Score ordered coverage from released, supported, stable physical states.

    Within a clause any object order is legal. A later clause cannot start
    manipulating an object (>15 mm from its initial position) until the
    preceding clause is fully placed. Any-color chooses its members through
    actual placements. Unselected members remain subject to collateral gates.
    Target regions are the union of the three existing 10 cm slot predicates.
    """

    def __init__(self, scene: CompositionSceneSpec, program: ProgramSpec, criteria: PlacementCriteria):
        self.scene, self.program, self.criteria = scene, program, criteria
        self.candidates = clause_candidates(scene, program)
        self.required = [
            int(clause.count or 0) if clause.family == "any_color" else len(indices)
            for clause, indices in zip(program.clauses, self.candidates, strict=True)
        ]
        self.allowed_ids = set().union(*(set(indices) for indices in self.candidates))
        self.trackers = {
            (object_id, slot): PlacementTracker(criteria)
            for indices in self.candidates
            for object_id in indices
            for slot in range(3)
        }
        self.reset(np.asarray(scene.initial_positions))

    def reset(self, initial_positions: np.ndarray) -> None:
        self.initial_positions = np.asarray(initial_positions, dtype=np.float64).copy()
        self.covered: list[set[int]] = [set() for _ in self.candidates]
        self.events: list[dict[str, Any]] = []
        self.failure: str | None = None
        self.latest_positions = self.initial_positions.copy()
        self.last_step = -1
        for tracker in self.trackers.values():
            tracker.reset()

    @property
    def active_clause(self) -> int:
        return next(
            (i for i, ids in enumerate(self.covered) if len(ids) < self.required[i]), len(self.covered)
        )

    def update(self, step: int, states: list[Any], support: np.ndarray, robot_force: np.ndarray) -> None:
        if step <= self.last_step:
            raise ValueError("program progress requires one strictly advancing control observation")
        self.last_step = step
        eligible_clause = self.active_clause
        self.latest_positions = np.asarray([state.pose_wxyz[:3] for state in states])
        for clause_index, (clause, indices) in enumerate(
            zip(self.program.clauses, self.candidates, strict=True)
        ):
            for object_id in indices:
                if (
                    clause_index > eligible_clause
                    and np.linalg.norm(self.latest_positions[object_id] - self.initial_positions[object_id])
                    > 0.015
                ):
                    self.failure = self.failure or "ORDER_DEPENDENCY_VIOLATION"
                state = states[object_id]
                for slot in range(3):
                    task = move_task(self.scene, object_id, clause.target, target_slot=slot)
                    self.trackers[(object_id, slot)].update(
                        step,
                        placement_checks(
                            pose=state.pose_wxyz,
                            linear_velocity=state.linear_velocity,
                            angular_velocity=state.angular_velocity,
                            half_extent_m=self.scene.half_extents_m[object_id],
                            target=task.target_position,
                            xy_tolerance_m=task.target_tolerance_m,
                            support_force_n=float(support[object_id]),
                            robot_contact_force_n=float(robot_force[object_id]),
                            criteria=self.criteria,
                        ),
                    )
                placed = any(self.trackers[(object_id, slot)].success for slot in range(3))
                if placed and object_id not in self.covered[clause_index]:
                    if clause_index != eligible_clause:
                        self.failure = self.failure or "ORDER_DEPENDENCY_VIOLATION"
                    self.covered[clause_index].add(object_id)
                    if len(self.covered[clause_index]) > self.required[clause_index]:
                        self.failure = self.failure or "EXCESS_COVERAGE"
                    self.events.append(
                        {
                            "control_step": step,
                            "clause": clause_index,
                            "object_id": object_id,
                            "target_id": clause.target,
                        }
                    )

    def report(self, *, safety_failed: bool = False) -> dict[str, Any]:
        selected = set().union(*self.covered)
        unselected = set(range(len(self.scene.legacy_colors))) - selected
        collateral = max(
            (float(np.linalg.norm(self.latest_positions[i] - self.initial_positions[i])) for i in unselected),
            default=0.0,
        )
        final_stable = all(any(self.trackers[(i, slot)].success for slot in range(3)) for i in selected)
        complete = all(
            len(ids) == required for ids, required in zip(self.covered, self.required, strict=True)
        )
        success = (
            complete and final_stable and collateral <= 0.015 and self.failure is None and not safety_failed
        )
        failure = self.failure
        if safety_failed:
            failure = "SAFETY_VIOLATION"
        elif complete and collateral > 0.015:
            failure = failure or "COLLATERAL_MOTION"
        return {
            "success": success,
            "failure_code": failure,
            "ordered_coverage_complete": complete,
            "final_released_stable": final_stable,
            "covered_objects": [sorted(ids) for ids in self.covered],
            "required_counts": self.required,
            "maximum_unrequested_displacement_m": collateral,
            "placement_events": self.events.copy(),
        }


class CompositionProgramEnv(CausalDualFrankaEnv):
    """One reset, one full instruction, native 18D actions until success/budget.

    Policy access is only policy_observation(): images, 16D proprio, language.
    Debug/scoring fields never enter that dictionary. There is no segment,
    route, teacher history, selected-object identifier or demonstration cursor.
    """

    def __init__(
        self,
        *,
        scene: CompositionSceneSpec,
        program: ProgramSpec,
        instruction: str | None = None,
        config: DualFrankaConfig | None = None,
        sampled_initial_configuration: bool = True,
    ):
        self.composition_scene, self.program = scene, program
        self.instruction = instruction or program.text_en
        self.sampled_initial_configuration = sampled_initial_configuration
        super().__init__(
            scene=scene.runtime_scene,
            config=replace(config or composition_sim_config(), terminate_on_success=True),
        )
        self.progress = ProgramProgress(scene, program, self.placement.criteria)

    def set_task(self, task) -> None:
        raise RuntimeError("full-program runtime forbids externally supplied segment/task boundaries")

    def begin_segment(self, task) -> None:
        self.set_task(task)

    def set_allowed_contact(self, robot_name: str, enabled: bool) -> None:
        raise RuntimeError("program contact permission is fixed by semantics and physical contacts")

    def reset(self, *, seed: int | None = None, options: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if options:
            raise ValueError("program reset accepts no privileged task/segment options")
        super().reset(seed=seed)
        if self.sampled_initial_configuration:
            _sample_initial_configuration(self, scene_seed=self.composition_scene.seed)
        initial = np.asarray([self.entity_state(name).pose_wxyz[:3] for name in self.world.object_names])
        self.progress.reset(initial)
        legal = {f"block_{object_id}" for object_id in self.progress.allowed_ids}
        for name in self.robot_names:
            self.supervisor.collisions.allowed_contact_objects[name] = legal.copy()
        return self.observation()

    def observation(self, *, render: bool = False) -> dict[str, Any]:
        observation = super().observation(render=render)
        observation["policy"]["language"] = self.instruction
        return observation

    def policy_observation(self, *, render: bool = True) -> dict[str, Any]:
        return self.observation(render=render)["policy"]

    @property
    def manifest(self) -> dict[str, Any]:
        return {
            **super().manifest,
            "benchmark": "causal_dual_franka_composition_native_program_v1",
            "program": self.program.to_dict(),
            "instruction": self.instruction,
            "initial_configuration": "sampled_deterministic"
            if self.sampled_initial_configuration
            else "canonical_home",
            "policy_fields": ["images", "proprio", "language"],
            "program_score_contract": {
                "version": 1,
                "between_clause_order": "prior clauses released before later-object motion >15mm",
                "within_clause_order": "any",
                "target_region": "union of three existing 10cm slot predicates",
                "demonstration_boundaries_consumed": False,
                "final_placement": "all selected objects remain supported, released and stable",
                "collateral_limit_m": 0.015,
            },
        }

    def _observe_grasps(self) -> None:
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

    def _success(self) -> bool:
        return self.progress.report(safety_failed=self._safety_failed)["success"]

    def _check_episode_boundary(self) -> None:
        if self.progress.failure:
            raise EpisodeBoundaryError(self.progress.failure)
        super()._check_episode_boundary()

    def step(self, command: ActionCommand | np.ndarray) -> StepResult:
        if not isinstance(command, ActionCommand) or command.contract not in {JOINT_POSITION, JOINT_VELOCITY}:
            raise ValueError("full-program runtime requires an explicit native 18D joint ActionCommand")
        return super().step(command)

    def _finish_step(self, supervisor_result) -> StepResult:
        support, force = self.object_contact_forces()
        self.progress.update(
            self.world.control_step,
            [self.entity_state(name) for name in self.world.object_names],
            support,
            force,
        )
        result = super()._finish_step(supervisor_result)
        result.info["program"] = self.progress.report(safety_failed=self._safety_failed)
        return replace(result, terminated=result.terminated or self.progress.failure is not None)
