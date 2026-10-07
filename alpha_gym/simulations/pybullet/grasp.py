"""Contact-derived grasp telemetry that never mutates object dynamics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

from alpha_gym.simulations.pybullet.world import DualFrankaWorld

GraspState = Literal["OPEN", "CLOSING", "CANDIDATE", "STABLE", "SLIPPING", "RELEASED"]


@dataclass(frozen=True)
class GraspEvidence:
    robot: str
    object_name: str | None
    state: GraspState
    left_finger_contact: bool
    right_finger_contact: bool
    opposing_contact_normals: bool
    normal_force_n: float
    stable_steps: int
    gripper_width_m: float
    object_height_m: float | None


class GraspTracker:
    """Infer stable grasps from bilateral finger contacts over time."""

    def __init__(
        self,
        world: DualFrankaWorld,
        *,
        stable_physics_steps: int = 24,
        min_force_n: float = 0.05,
    ) -> None:
        self.world = world
        self.stable_physics_steps = int(stable_physics_steps)
        self.min_force_n = float(min_force_n)
        self._stable_counts = {name: 0 for name in world.robot_names}
        self._last_object: dict[str, str | None] = {name: None for name in world.robot_names}
        self._last_step = {name: -1 for name in world.robot_names}
        self._cached: dict[str, GraspEvidence] = {}
        self._previous_state: dict[str, GraspState] = {name: "OPEN" for name in world.robot_names}

    def reset(self) -> None:
        self._cached.clear()
        for name in self.world.robot_names:
            self._last_step[name] = -1
            self._stable_counts[name] = 0
            self._last_object[name] = None
            self._previous_state[name] = "OPEN"

    def get_state(self) -> dict:
        return {
            "counts": self._stable_counts.copy(),
            "objects": self._last_object.copy(),
            "states": self._previous_state.copy(),
            "steps": self._last_step.copy(),
            "evidence": {name: asdict(e) for name, e in self._cached.items()},
        }

    def set_state(self, state: dict) -> None:
        self.reset()
        for name in self.world.robot_names:
            self._stable_counts[name] = int(state["counts"][name])
            self._last_object[name] = state["objects"][name]
            self._previous_state[name] = state["states"][name]
            self._last_step[name] = int(state["steps"][name])
        self._cached = {name: GraspEvidence(**row) for name, row in state["evidence"].items()}

    def _contacts_for(self, robot_name: str, object_name: str):
        robot = self.world.robots[robot_name]
        body_id = self.world.object_body_id(object_name)
        contacts = self.world.contact_points(body_a=robot.body_id, body_b=body_id)
        by_finger: dict[int, list] = {link: [] for link in robot.fingertip_link_ids}
        for contact in contacts:
            link_a = int(contact[3])
            if link_a in by_finger and float(contact[9]) >= self.min_force_n:
                by_finger[link_a].append(contact)
        return by_finger

    def update(self, robot_name: str, object_name: str | None) -> GraspEvidence:
        step = self.world.physics_step
        cached = self._cached.get(robot_name)
        if self._last_step[robot_name] == step and cached is not None and cached.object_name == object_name:
            return cached
        consecutive = self._last_step[robot_name] == step - 1
        self._last_step[robot_name] = step
        robot = self.world.robots[robot_name]
        width = robot.gripper_width()
        opposing = False
        if object_name is None:
            bilateral = False
            left_contact = right_contact = False
            force = 0.0
            object_height = None
        else:
            by_finger = self._contacts_for(robot_name, object_name)
            left_contact = bool(by_finger[robot.fingertip_link_ids[0]])
            right_contact = bool(by_finger[robot.fingertip_link_ids[1]])
            if left_contact and right_contact:
                left_normal = np.mean(
                    [
                        np.asarray(contact[7], dtype=np.float64)
                        for contact in by_finger[robot.fingertip_link_ids[0]]
                    ],
                    axis=0,
                )
                right_normal = np.mean(
                    [
                        np.asarray(contact[7], dtype=np.float64)
                        for contact in by_finger[robot.fingertip_link_ids[1]]
                    ],
                    axis=0,
                )
                left_normal /= max(float(np.linalg.norm(left_normal)), 1e-12)
                right_normal /= max(float(np.linalg.norm(right_normal)), 1e-12)
                opposing = float(np.dot(left_normal, right_normal)) <= -0.25
            bilateral = left_contact and right_contact
            force = float(sum(float(c[9]) for contacts in by_finger.values() for c in contacts))
            object_height = float(self.world.entity_state(object_name).pose_wxyz[2])

        if bilateral and consecutive and object_name == self._last_object[robot_name]:
            self._stable_counts[robot_name] += 1
        elif bilateral:
            self._stable_counts[robot_name] = 1
        else:
            self._stable_counts[robot_name] = 0
        previous = self._previous_state[robot_name]
        if width > 0.072 and not bilateral:
            state: GraspState = "RELEASED" if previous not in {"OPEN", "RELEASED"} else "OPEN"
        elif bilateral and self._stable_counts[robot_name] >= self.stable_physics_steps:
            state = "STABLE"
        elif bilateral:
            state = "CANDIDATE"
        elif previous == "STABLE" and width < 0.065:
            state = "SLIPPING"
        else:
            state = "CLOSING"
        self._last_object[robot_name] = object_name if bilateral else None
        self._previous_state[robot_name] = state
        evidence = GraspEvidence(
            robot=robot_name,
            object_name=object_name,
            state=state,
            left_finger_contact=left_contact,
            right_finger_contact=right_contact,
            opposing_contact_normals=opposing,
            normal_force_n=force,
            stable_steps=self._stable_counts[robot_name],
            gripper_width_m=width,
            object_height_m=object_height,
        )

        self._cached[robot_name] = evidence
        return evidence


__all__ = ["GraspEvidence", "GraspState", "GraspTracker"]
