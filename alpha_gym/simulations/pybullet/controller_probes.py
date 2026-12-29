"""CPU-only development probes for contact and synchronized position control.

These fixtures are separate from benchmark worlds. Sensor-free, bounded
references are fixed before execution. Contacts and fixture state are used
only for scoring. They never modify a motor target or supply force feedback.
"""

from __future__ import annotations

import json

import numpy as np

from ..paths import SKILLS, gripper, joint_path, pose_path, synchronized
from .world import DualFrankaWorld

_DT = 1 / 20


def _fixture(world, kind, center):
    p, client = world.p, world.client
    radii = {"button": [0.028, 0.085, 0.007], "knob": [0.025, 0.018, 0.017], "surface": [0.085, 0.090, 0.004]}
    pos = center + {"button": [0, 0, -0.025], "knob": [0, 0, 0.011], "surface": [-0.045, 0, -0.039]}[kind]
    box = p.createCollisionShape(p.GEOM_BOX, halfExtents=radii[kind], physicsClientId=client)
    if kind == "surface":
        return p.createMultiBody(0, box, basePosition=pos, physicsClientId=client)
    button = kind == "button"
    quat = [[0, 0, 0, 1]]
    device = p.createMultiBody(
        baseMass=0,
        basePosition=pos,
        linkMasses=[0.15],
        linkCollisionShapeIndices=[box],
        linkVisualShapeIndices=[-1],
        linkPositions=[[0, 0, 0]],
        linkOrientations=quat,
        linkInertialFramePositions=[[0, 0, 0]],
        linkInertialFrameOrientations=quat,
        linkParentIndices=[0],
        linkJointTypes=[p.JOINT_PRISMATIC if button else p.JOINT_REVOLUTE],
        linkJointAxis=[[0, 0, -1] if button else [0, 0, 1]],
        physicsClientId=client,
    )
    p.changeDynamics(device, 0, lateralFriction=1.2, physicsClientId=client)
    if button:
        p.setJointMotorControl2(
            device, 0, p.POSITION_CONTROL, targetPosition=0, force=5, physicsClientId=client
        )
    else:
        p.setJointMotorControl2(
            device, 0, p.VELOCITY_CONTROL, targetVelocity=0, force=0.01, physicsClientId=client
        )
    return device


def _trajectory(start, kind):
    def line(origin, delta, n):
        return pose_path(origin, translation=delta, steps=n, dt=_DT)

    if kind == "knob":
        close = gripper(0.08, 0.029, steps=16, dt=_DT, speed_m_s=0.08, width_bounds_m=(0, 0.08))
        twist = pose_path(start, rotation=(0, 0, 0.48), steps=16, dt=_DT)
        hold = np.tile(start, (16, 1))
        angle = np.tile(twist[-1], (16, 1))
        opening = gripper(0.029, 0.08, steps=16, dt=_DT, speed_m_s=0.08, width_bounds_m=(0, 0.08))
        return synchronized(
            pose=np.vstack([hold, twist, angle]), width=np.vstack([close, np.full((16, 1), 0.029), opening])
        )
    dz = 0.031 if kind == "button" else 0.027
    paths = [line(start, (0, 0, -dz), 12)]
    if kind == "surface":
        for x in (-0.09, 0.09):
            paths.append(line(paths[-1][-1], (x, 0, 0), 24))
    else:
        paths.append(np.tile(paths[-1][-1], (5, 1)))
    paths.append(line(paths[-1][-1], (0, 0, dz), 12))
    return synchronized(pose=np.vstack(paths), width=[[0.08]])


def _contact(world, kind, removed):
    client, p = world.client, world.p
    arm = world.robots["left"]
    start = arm.ee_pose_wxyz()
    device = _fixture(world, kind, start[:3])
    samples, positions = [], []
    overlaps: list[float] = []
    for tick, reference in enumerate(_trajectory(start, kind)):
        pose = start if removed == "pose_path" else reference["pose"]
        solution = arm.solve_ik(pose[:3], pose[3:], local_only=True, precise=True)
        if not solution.valid:
            raise RuntimeError(f"IK failed at {kind} tick {tick}")
        # One bounded position target per control interval.
        q = arm.arm_qpos()
        dq = arm.max_velocities * _DT * world.config.joint_speed_fraction
        width = 0.08 if removed == "gripper" else reference["width"][0]
        arm.set_targets(q + np.clip(solution.qpos - q, -dq, dq), width)
        world.step_physics(world.config.physics.substeps_per_control)
        points = p.getContactPoints(bodyA=arm.body_id, bodyB=device, physicsClientId=client)
        contacts = [c for c in points if c[3] in arm.fingertip_link_ids]
        overlaps.extend(-float(c[8]) for c in contacts)
        if kind != "surface":
            positions.append(float(p.getJointState(device, 0, physicsClientId=client)[0]))
        if contacts:
            samples.append((tick, float(arm.ee_pose_wxyz()[0]), len({c[3] for c in contacts})))
    evidence = dict(
        steps=tick + 1, contact_ticks=len(samples), penetration_m=max(overlaps, default=0.0), target=kind
    )
    ok = bool(samples) and evidence["penetration_m"] <= 0.005
    if kind == "button":
        evidence.update(stroke_m=max(positions), returned_m=positions[-1])
        ok &= max(positions) >= 0.005 and abs(positions[-1]) < 0.002 and not contacts
    elif kind == "knob":
        bilateral = sum(n == 2 for _, _, n in samples)
        evidence.update(angle_rad=positions[-1], bilateral_ticks=bilateral, width_m=arm.gripper_width())
        ok &= bilateral >= 8 and positions[-1] > 0.30 and arm.gripper_width() > 0.07 and not contacts
    else:
        # Check a connected contact stroke in each direction, not merely two endpoints.
        def stroke(lo, hi):
            xs = [x for i, x, _ in samples if lo <= i < hi]
            return xs[-1] - xs[0] if len(xs) >= 20 else 0.0

        evidence.update(outbound_m=stroke(12, 36), return_m=stroke(36, 60))
        ok &= evidence["outbound_m"] <= -0.07 and evidence["return_m"] >= 0.07 and not contacts
    return dict(evidence, passed=bool(ok))


def _dual(world, removed):
    refs = {}
    for name, arm in world.robots.items():
        initial = arm.arm_qpos()
        goal = initial.copy()
        goal[0] += 0.15
        refs[name] = joint_path(
            initial,
            goal,
            steps=18,
            dt=_DT,
            speed=arm.max_velocities,
            limits=np.column_stack([arm.lower_limits, arm.upper_limits]),
        )
    errors, symmetry = [], []
    for ref in synchronized(**refs):
        for name, q in ref.items():
            if removed != "joint_path":
                world.robots[name].set_targets(q, 0.08)
        world.step_physics(world.config.physics.substeps_per_control)
        arms = world.robots
        for name, q in ref.items():
            errors.append(np.max(abs(arms[name].arm_qpos() - q)))
        left, right = (arms[s].ee_pose_wxyz() for s in ("left", "right"))
        symmetry.append(abs(left[1] + right[1]))
    return dict(
        target="dual",
        steps=18,
        max_tracking_rad=float(max(errors)),
        max_asymmetry_m=float(max(symmetry)),
        excursion_m=float(abs(left[1])),
        passed=bool(max(errors) < 0.01 and max(symmetry) < 0.002 and abs(left[1]) > 0.07),
    )


def _trial(removed=None):
    records = {}
    for skill, spec in SKILLS.items():
        if not spec.fixture:
            continue
        with DualFrankaWorld() as world:
            result = (
                _dual(world, removed) if spec.fixture == "dual" else _contact(world, spec.fixture, removed)
            )
        records[skill] = dict(result, required=list(spec.channels))
    return records


def run_probes():
    """Ablate one reference channel at a time by substituting an initial hold.

    There is no mobile task here. Base ablation is a negative control. The
    ablation acts above IK, leaving the underlying simulator motors intact.
    """
    return dict(
        schema="alpha_gym.controller_probes/v1",
        fixture_only=True,
        control_hz=20,
        bounded_position_only=True,
        measured=_trial(),
        pending=[k for k, spec in SKILLS.items() if not spec.fixture],
        ablation={name: _trial(name) for name in ("joint_path", "pose_path", "gripper", "base_path")},
    )


if __name__ == "__main__":
    print(json.dumps(run_probes(), indent=2))
