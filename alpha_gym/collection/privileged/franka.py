"""Host-only geometric groundings for ordered Dual Franka composition.

All poses, object IDs and witnesses returned here belong to the private trace.
A certificate covers robot motion against the reset snapshot with a parked
second arm. Object dynamics, gripper contact and final success need execution.
"""

from __future__ import annotations

import math
import os
from contextlib import ExitStack
from functools import lru_cache

import numpy as np

from alpha_gym.benchmarks.franka_dual_pnp_compose.scene import move_task

from ..harness.adapters.franka import _panda, _plan


def _witness(runtime, model, home, source, target, yaw, size, obstacles=None):
    """Check all IK waypoint segments, including both parked-arm transitions."""
    arm = model.name
    block = dict(xy=source[:2], yaw=yaw, size=size)
    plan = _plan(model, block, target[:2], home[arm])
    if plan is None:
        return None
    pick, place = plan
    via = np.empty((0, 7))
    if obstacles is not None:
        from .vamp import approach

        route = approach(home[arm], pick[-1], obstacles)
        if route is None:
            return None
        via = route
    waypoints = np.vstack([via, pick[::-1], pick[1:], place[::-1], place[1:], home[arm]])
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
        approach_samples=len(via),
        approach_planner="vamp_rrtc" if obstacles is not None else "direct",
        pick_samples=len(pick),
        place_samples=len(place),
        joint_length_rad=length,
    )


def search_plans(env):
    """Assign actual blocks to slots in clause order. Ground only promising edges."""
    from dataclasses import asdict

    from ..planning.symbolic import Operator, Problem, SearchStats, search

    runtime = env._backend._runtime
    if runtime.world.control_step:
        raise ValueError("Franka geometric search requires a fresh reset")
    scene = runtime.composition_scene
    progress = runtime.progress
    arms = ("left", "right")
    home = {arm: runtime.world.robots[arm].arm_qpos() for arm in arms}
    poses = [runtime.entity_state(f"block_{i}").pose_wxyz for i in range(len(scene.half_extents_m))]
    objects = {f"block{i}": "item" for i in range(len(poses))}
    initial = {("available", name) for name in objects}
    operators, goals, edges = [], set(), {}
    previous = None
    for number, clause in enumerate(runtime.program.clauses):
        zone = clause.target
        for j in range(progress.required[number]):
            stage = f"stage{number}-{j}"
            objects[stage] = "stage"
            goals.add(("completed", stage))
            initial.add(("pending", stage))
            for index in progress.candidates[number]:
                item = f"block{index}"
                for slot in range(3):
                    dest = f"zone{zone}-slot{slot}"
                    objects[dest] = "slot"
                    initial.add(("vacant", dest))
                    name = f"transfer-{item}-{dest}-{stage}"
                    use = frozenset({("available", item), ("vacant", dest), ("pending", stage)})
                    pre = use if previous is None else use | {("completed", previous)}
                    effects = frozenset({("completed", stage), ("placed", item, dest)})
                    direct_side = (poses[index][0] < 0) == (zone == 0)
                    cost = 1.0 if direct_side else 1.4
                    operators.append(Operator(name, pre, effects, use, cost))
                    edges[name] = (int(index), zone, slot, number)
            previous = stage
    problem = Problem(objects, frozenset(initial), frozenset(goals), tuple(operators))
    stats = SearchStats()
    with ExitStack() as pool:
        models = {arm: pool.enter_context(_panda(arm)) for arm in arms}

        motion = os.getenv("ALPHA_GYM_TAMP_MOTION", "direct")
        clouds = {}
        if motion == "vamp":
            from .vamp import obstacles

            clouds = {n: obstacles(models[n], poses, scene.half_extents_m) for n in arms}
        elif motion != "direct":
            raise ValueError("ALPHA_GYM_TAMP_MOTION must be direct or vamp")

        @lru_cache(maxsize=128)
        def path(index, arm, source, target):
            pose = poses[index]
            yaw = 2 * math.atan2(pose[6], pose[3])
            return _witness(
                runtime,
                models[arm],
                home,
                source,
                target,
                yaw,
                2 * scene.half_extents_m[index],
                clouds.get(arm),
            )

        def ground(op, prefix):
            index, zone, slot, number = edges[op.name]
            task = move_task(scene, index, zone, target_slot=slot)
            start = tuple(poses[index][:3].tolist())
            end = tuple(task.target_position.tolist())
            place = "left" if end[0] < 0 else "right"
            pick = place if abs(start[0]) < 0.035 else ("left" if start[0] < 0 else "right")
            legs = []
            if place == pick:
                direct = path(index, pick, start, end)
                if direct:
                    legs = [direct]
            else:
                for y in (-0.035, -0.075, 0.0):
                    relay = (0.0, y, scene.half_extents_m[index])
                    first = path(index, pick, start, relay)
                    second = path(index, place, relay, end) if first else None
                    if first and second:
                        legs = [dict(first, relay=True), second]
                        break
            if legs:
                yield [dict(leg, object=f"block_{index}", clause=number, target_slot=slot) for leg in legs]

        results = []
        # This conservative filter always plans from the parked joints in the
        # reset scene. The same block/slot/clause query has the same outcome.
        for ops, bindings in search(problem, ground, stats=stats, cache_key=lambda op, _: edges[op.name]):
            moves = [leg for binding in bindings for leg in binding]
            results.append(
                dict(
                    moves=moves,
                    operators=ops,
                    cost=sum(m["joint_length_rad"] for m in moves),
                    collision_scope="native_supervisor_reset_scene",
                    initial_joints={k: v.tolist() for k, v in home.items()},
                    dynamics_verified=False,
                )
            )
        return sorted(results, key=lambda r: r["cost"]), dict(
            **problem.pddl(), search=asdict(stats), geometry_cache=path.cache_info()._asdict()
        )


def candidates(env) -> list[dict]:
    return search_plans(env)[0]
