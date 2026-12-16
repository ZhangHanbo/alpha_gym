"""Host-only geometric groundings for ordered Dual Franka composition.

All poses, object IDs and witnesses returned here belong to the private trace.
A certificate covers robot motion against the reset snapshot with a parked
second arm. Object dynamics, gripper contact and final success need execution.
"""

from __future__ import annotations

import math
from contextlib import ExitStack
from functools import lru_cache

import numpy as np

from alpha_gym.benchmarks.franka_dual_pnp_compose.scene import move_task

from ..harness.adapters.franka import _panda, _plan


def _witness(runtime, model, home, source, target, yaw, size):
    """Check all IK waypoint segments, including both parked-arm transitions."""
    arm = model.name
    block = dict(xy=source[:2], yaw=yaw, size=size)
    plan = _plan(model, block, target[:2], home[arm])
    if plan is None:
        return None
    pick, place = plan
    waypoints = np.vstack([pick[::-1], pick[1:], place[::-1], place[1:], home[arm]])
    start = home
    length = 0.0
    for q in waypoints:
        end = {**home, arm: q}
        safe, _ = runtime.supervisor.trajectory_is_safe(start, end)
        if not safe:
            return None
        length += float(np.linalg.norm(start[arm] - q))
        start = end
    return dict(
        arm=arm,
        source=list(source),
        target=list(target),
        yaw_rad=yaw,
        joint_waypoints=waypoints.tolist(),
        joint_length_rad=length,
    )


def candidates(env) -> list[dict]:
    """Enumerate up to three distinct complete plans without stepping the source world."""
    runtime = env._backend._runtime
    if runtime.world.control_step:
        raise ValueError("Franka geometric search requires a fresh reset")
    scene = runtime.composition_scene
    progress = runtime.progress
    arms = ("left", "right")
    home = {arm: runtime.world.robots[arm].arm_qpos() for arm in arms}
    poses = [runtime.entity_state(f"block_{i}").pose_wxyz for i in range(len(scene.half_extents_m))]
    with ExitStack() as pool:
        models = {arm: pool.enter_context(_panda(arm)) for arm in arms}

        @lru_cache(maxsize=128)
        def path(index, arm, source, target):
            pose = poses[index]
            yaw = 2 * math.atan2(pose[6], pose[3])
            return _witness(runtime, models[arm], home, source, target, yaw, 2 * scene.half_extents_m[index])

        def ground(index, zone, slot):
            task = move_task(scene, index, zone, target_slot=slot)
            start = tuple(poses[index][:3].tolist())
            target = tuple(task.target_position.tolist())
            placing_arm = "left" if target[0] < 0 else "right"
            picking_arm = placing_arm if abs(start[0]) < 0.035 else ("left" if start[0] < 0 else "right")
            if placing_arm == picking_arm:
                direct = path(index, picking_arm, start, target)
                return [direct] if direct else None
            # Cross-table handoffs release on the table before regrasping.
            for y in (-0.035, -0.075, 0.0):
                relay = (0.0, y, scene.half_extents_m[index])
                first = path(index, picking_arm, start, relay)
                second = path(index, placing_arm, relay, target) if first else None
                if first and second:
                    return [dict(first, relay=True), second]
            return None

        results = []
        seen = set()
        for variant in range(9):
            moves = []
            reserved = set()
            for number, clause in enumerate(runtime.program.clauses):
                ids = sorted(
                    progress.candidates[number], key=lambda i: poses[i][0], reverse=clause.target == 2
                )
                offset = (variant % 3) % len(ids)
                order = (ids[offset:] + ids[:offset])[: progress.required[number]]
                for j, index in enumerate(order):
                    slot = (j + variant // 3 + (variant if len(ids) == 1 else 0)) % 3
                    if (clause.target, slot) in reserved:
                        break
                    legs = ground(index, clause.target, slot)
                    if not legs:
                        break
                    reserved.add((clause.target, slot))
                    for leg in legs:
                        moves.append(dict(leg, object=f"block_{index}", clause=number, target_slot=slot))
                else:
                    continue
                break
            else:
                identity = tuple((m["object"], m["arm"], m["target_slot"]) for m in moves)
                if identity not in seen:
                    seen.add(identity)
                    results.append(
                        dict(
                            moves=moves,
                            cost=sum(m["joint_length_rad"] for m in moves),
                            collision_scope="native_supervisor_reset_scene",
                            initial_joints={k: v.tolist() for k, v in home.items()},
                            dynamics_verified=False,
                        )
                    )
                if len(results) == 3:
                    break
        return sorted(results, key=lambda r: r["cost"])
