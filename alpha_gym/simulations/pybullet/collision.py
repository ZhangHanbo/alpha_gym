"""Predictive clearance checks and unfiltered physical contact diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

from alpha_gym.simulations.pybullet.world import DualFrankaWorld


@dataclass(frozen=True)
class CollisionFinding:
    code: str
    body_a: str
    link_a: str
    body_b: str
    link_b: str
    distance_m: float


class CollisionMonitor:
    def __init__(self, world: DualFrankaWorld, allowed_contact_object: dict[str, str | None]):
        self.world = world
        self.config = world.config
        self.allowed_contact_object = allowed_contact_object
        # Contact permission alone never lowers the free-space arm margin.
        # The environment updates this separate state from physical grasp and
        # receiver proximity observations using the same rule for every policy.
        self.handover_contact_object: str | None = None
        self.payload_carriers: dict[str, str] = {}
        self.allowed_contact_objects: dict[str, set[str]] = {"left": set(), "right": set()}

    def contact_is_allowed(self, robot_name: str, object_name: str) -> bool:
        return (
            object_name == self.allowed_contact_object[robot_name]
            or object_name in self.allowed_contact_objects[robot_name]
        )

    def _link_name(self, body_id: int, link_id: int) -> str:
        name = self.world.body_name(body_id)
        robot = self.world.robots.get(name)
        if robot is None:
            return "base"
        return robot.link_name_by_index.get(int(link_id), f"link_{link_id}")

    def _finding_from_point(self, code: str, point) -> CollisionFinding:
        body_a, body_b = int(point[1]), int(point[2])
        link_a, link_b = int(point[3]), int(point[4])
        return CollisionFinding(
            code=code,
            body_a=self.world.body_name(body_a),
            link_a=self._link_name(body_a, link_a),
            body_b=self.world.body_name(body_b),
            link_b=self._link_name(body_b, link_b),
            distance_m=float(point[8]),
        )

    def findings(self, *, predictive: bool = True) -> tuple[CollisionFinding, ...]:
        p = self.world.p
        client = self.world.client
        threshold = self.config.min_safe_distance_m
        findings: list[CollisionFinding] = []
        left, right = self.world.robots["left"], self.world.robots["right"]

        # During a deliberate load transfer both hands may surround the same
        # small object.  The normal 6 mm free-space margin is geometrically
        # impossible near adjacent faces of the smallest supported cube, so a
        # separately configured positive handover margin requires an observed
        # transfer state in addition to contact permission for that object.
        # Negative distance (actual penetration) is never exempted.
        shared_object = self.handover_contact_object
        arm_arm_threshold = (
            self.config.handover_min_safe_distance_m
            if shared_object is not None
            and self.contact_is_allowed("left", shared_object)
            and self.contact_is_allowed("right", shared_object)
            else threshold
        )

        for point in p.getClosestPoints(
            left.body_id,
            right.body_id,
            distance=arm_arm_threshold,
            physicsClientId=client,
        ):
            findings.append(self._finding_from_point("ARM_ARM_CLEARANCE", point))

        for robot_name, robot in self.world.robots.items():
            # Base link is intentionally tangent to the table edge; moving links
            # must retain clearance.
            for point in p.getClosestPoints(
                robot.body_id,
                self.world.table_id,
                distance=threshold,
                physicsClientId=client,
            ):
                if int(point[3]) == -1:
                    continue
                findings.append(self._finding_from_point("TABLE_CLEARANCE", point))

            for object_name in self.world.object_names:
                object_id = self.world.object_body_id(object_name)
                for point in p.getClosestPoints(
                    robot.body_id,
                    object_id,
                    distance=threshold,
                    physicsClientId=client,
                ):
                    if self.contact_is_allowed(robot_name, object_name):
                        # Contact is permitted only within a declared solver tolerance.
                        # Palm/body penetration is never exempted.
                        if int(point[3]) in robot.fingertip_link_ids:
                            tolerance = self.config.allowed_finger_penetration_m
                            if predictive:
                                tolerance *= self.config.preventive_finger_penetration_fraction
                            if float(point[8]) >= -tolerance:
                                continue
                        elif float(point[8]) >= -self.config.forbidden_penetration_tolerance_m:
                            continue
                    findings.append(self._finding_from_point("OBJECT_CLEARANCE", point))

            # Self-collision: only negative-distance contacts are rejected here;
            # adjacent and fixed gripper links can legitimately be within the
            # broader preventive clearance.
            seen: set[tuple[int, int]] = set()
            for point in p.getContactPoints(
                bodyA=robot.body_id,
                bodyB=robot.body_id,
                physicsClientId=client,
            ):
                link_a, link_b = int(point[3]), int(point[4])
                pair = (min(link_a, link_b), max(link_a, link_b))
                if link_a == link_b or pair in seen:
                    continue
                seen.add(pair)
                if float(point[8]) < -1e-5:
                    findings.append(self._finding_from_point("SELF_COLLISION", point))
        return tuple(findings)

    def measure(self) -> dict[str, float]:
        """Read actual contacts, including allowed grasp contacts, every substep."""
        minimum_all = minimum_allowed = minimum_forbidden = 0.0
        maximum_force = 0.0
        violations = 0
        for point in self.world.p.getContactPoints(physicsClientId=self.world.client):
            distance, force = float(point[8]), float(point[9])
            minimum_all = min(minimum_all, distance)
            maximum_force = max(maximum_force, force)
            point_violates = False
            for a, b, link in (
                (int(point[1]), int(point[2]), int(point[3])),
                (int(point[2]), int(point[1]), int(point[4])),
            ):
                robot = next((r for r in self.world.robots.values() if r.body_id == a), None)
                if robot is None or (b == self.world.table_id and link == -1):
                    continue
                allowed_names = self.allowed_contact_objects[robot.name].copy()
                if (allowed := self.allowed_contact_object[robot.name]) is not None:
                    allowed_names.add(allowed)
                is_grasp = link in robot.fingertip_link_ids and any(
                    b == self.world.object_body_id(name) for name in allowed_names
                )
                tolerance = (
                    self.config.allowed_finger_penetration_m
                    if is_grasp
                    else self.config.forbidden_penetration_tolerance_m
                )
                if is_grasp:
                    minimum_allowed = min(minimum_allowed, distance)
                if distance < -tolerance:
                    minimum_forbidden = min(minimum_forbidden, distance)
                    point_violates = True
            violations += int(point_violates)
        return {
            "minimum_all_contact_distance_m": minimum_all,
            "minimum_allowed_contact_distance_m": minimum_allowed,
            "minimum_forbidden_distance_m": minimum_forbidden,
            "maximum_contact_force_n": maximum_force,
            "violating_contact_count": float(violations),
        }
