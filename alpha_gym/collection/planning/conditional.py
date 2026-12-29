"""Closed, inspectable public programs. No environment handle or case is accepted here.

Each call below enters the ordinary agent dispatcher. The same entry point is
used during discovery and frozen execution. Only the *rule* is frozen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..harness.contracts import Program
from ..harness.registry import registry_id

BLOCK = "move the largest 1 blocks to the left target zone"
DRAWER = "put the bowl inside the top drawer and leave it open"
ROUTES = {"placed": ("direct", "relay"), "inside": ("open", "insert")}


@dataclass(frozen=True)
class ConditionalProgram(Program):
    schema: str = "alpha_gym.conditional/v1"
    selector: str = "observed"


def decode(data):
    payload: dict[str, Any] = dict(data, calls=tuple(data["calls"]))
    return ConditionalProgram(**payload) if "schema" in payload else Program(**payload)


def candidates(goal, profile, specs, models):
    """Regress both routes to public tool capabilities, including evidence acquisition."""
    from .regression import regress

    if goal not in ROUTES or profile not in ("benchmark_rgb", "robot_rgbd"):
        return
    if goal == "inside" and profile != "robot_rgbd":
        return
    sequence: tuple[str, ...]
    if goal == "inside":
        if not all(list(regress(effect, specs)) for effect in ("opened", "placed")):
            return
        sequence = ("locate", "open", "carry")
    else:
        sequence = ("locate", "plan_motion", "execute_trajectory", "check_placement")
    if not set(sequence) <= specs.keys():
        return
    for choice in (*ROUTES[goal], "observed", "recover"):
        yield ConditionalProgram(
            goal,
            sequence,
            profile,
            registry_id(specs, models),
            retry_limit=2 if choice == "recover" else 0,
            selector=choice,
        )


def select(goal, selector, evidence):
    """A categorical choice precedes any trajectory command. Ambiguity stops motion."""
    if evidence.get("status") != "success":
        return None
    if selector in ROUTES[goal]:
        return selector
    if goal == "inside":
        return {"open": "insert", "closed": "open"}.get(evidence.get("opening"))
    block = largest(evidence)
    if block is not None:
        return "direct" if block["xy"][0] <= 0.03 else "relay"
    return None


def largest(scene):
    eligible = [b for b in scene.get("blocks", ()) if b["xy"][1] > 0.06]
    return max(eligible, key=lambda item: item["size"], default=None)


def block_leg(call, block, arm, target):
    motion = call("plan_motion", source=block, arm=arm, target=target)
    if motion["status"] != "success":
        return motion
    result = call("execute_trajectory", plan_id=motion["plan_id"])
    if result["status"] != "success":
        return result
    return call("check_placement", target=target, color=block["color"])


def _transfer(call, scene, route):
    block = largest(scene)
    if block is None or "left" not in scene.get("pads", {}):
        return dict(status="uncertain", reason="object_not_visible")
    if route == "relay":
        leg = block_leg(call, block, "right", [0.0, -0.035])
        if leg["status"] != "success":
            return leg
        block = leg["block"]
    target = (np.asarray(scene["pads"]["left"]) + [0.09, -0.055]).tolist()
    return block_leg(call, block, "left", target)


def _insert(call, route, yaw=-1.36, pitch=0.36):
    if route == "open":
        result = call("open", object="top drawer", pull_m=0.153)
        if result["status"] != "success":
            return result
    return call("carry", object="bowl", target="open top drawer", rim_yaw=yaw, wrist_pitch=pitch)


def observe_route(call, goal):
    return call("locate", **({"query": "top drawer state"} if goal == "inside" else {}))


def choose_and_act(call, goal, selector):
    evidence = observe_route(call, goal)
    route = select(goal, selector, evidence)
    if not route:
        return dict(status="uncertain", reason="insufficient_evidence")
    if goal == "placed":
        return _transfer(call, evidence, route)
    return _insert(call, route)


def repair(call, observe, goal, failure, strategy):
    """Re-estimate from live feedback. Never reuse a plan ID across a tick."""
    if strategy not in ("retry", "adjust", "replan"):
        raise ValueError("Unknown response")
    if strategy == "replan":
        call("reobserve")
    if strategy != "retry" and goal == "inside" and failure.get("reason") == "tracking_error":
        # Release the wrist from a blocked descent before attempting a fresh grasp.
        state = observe()["proprioception"]
        if failure.get("stage") in {"approach", "align", "descend"}:
            lift = call(
                "move_to_pose",
                position=(np.asarray(state["robot0_eef_pos"]) + [0, 0, 0.055]).tolist(),
                quaternion_wxyz=np.roll(state["robot0_eef_quat"], 1).tolist(),
                grip="open",
                max_steps=24,
                step_m=0.018,
            )
            if lift["status"] != "success":
                return lift
    if strategy == "retry" and goal == "inside":
        if failure.get("stage") in {"pull", "orient", "retreat", "clear_view"}:
            return call("open", object="top drawer", pull_m=0.153)
        return _insert(call, "insert")
    if goal == "inside":
        evidence = observe_route(call, goal)
        route = select(goal, "observed", evidence)
        if route:
            return _insert(call, route, -1.17 if strategy == "adjust" else -1.57, 0.42)
        return evidence
    return choose_and_act(call, goal, "observed")


def run(ctx, program):
    instruction = ctx.obs["instruction"].strip().lower().rstrip(".")
    goal = {BLOCK: "placed", DRAWER: "inside"}.get(instruction)
    if program not in candidates(goal, ctx.profile, ctx.specs, ctx.models):
        raise ValueError("Unbound public goal, program or capability")
    result = choose_and_act(ctx.call, goal, program.selector)
    for strategy in ("adjust", "replan")[: program.retry_limit]:
        if result["status"] not in ("failed", "uncertain") or result.get("reason") == "tool_error":
            break
        result = repair(ctx.call, lambda: ctx.obs, goal, result, strategy)
    return result["status"]
