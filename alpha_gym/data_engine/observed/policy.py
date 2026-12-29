"""A closed-loop, public-sensor policy for the single bowl-to-plate diagnostic."""

from __future__ import annotations

from alpha_gym.collection.harness.adapters.libero_counter import plate_source, trajectory

from .choice import choose
from .monitor import inspect_motion
from .panda import Panda


def _signal(step, horizon, visible, reachable=None):
    return {
        "step": step,
        "observed": step,
        "visible": visible,
        "reachable": reachable,
        "remaining": max(0, horizon - step),
        "pending": False,
    }


def _plan(item, site, source, anchor):
    try:
        stages = trajectory(item, site, source, anchor)
    except ValueError:
        return {"status": "refused", "reason": "incompatible_landmarks"}
    targets = []
    for phase, position, grip, steps, speed in stages:
        command = {"grip": grip, "max_steps": steps}
        if position is not None:
            command.update(position=position.tolist(), quaternion_wxyz=[0.0, 1.0, 0.0, 0.0], step_m=speed)
        targets.append({"phase": phase, "command": command})
    return {"status": "success", "targets": targets, "method": "counter_transfer_v1"}


def _observe(rec, observation, horizon, tick):
    signal = _signal(tick(), horizon, "agentview" in observation["cameras"])
    action = choose(signal)
    if action == "preview":
        return True
    if action == "observe" and "robot0_eye_in_hand" in observation["cameras"]:
        # This sensor is already captured. Selecting it does not create another frame.
        rec.native(
            "observe",
            {"camera": "robot0_eye_in_hand"},
            "check_alternate_view",
            {"signal": signal, "choice": action},
        )
    rec.dispatch(
        "defer",
        {},
        "request_calibrated_scene_view",
        {"choice": action},
        lambda: {"status": "refused", "reason": "fixed_view_required"},
    )
    return False


def execute(rec, observe, horizon, tick):
    obs = observe()
    if not _observe(rec, obs, horizon, tick):
        return
    item = plate_source(obs["instruction"])
    if item != "counter bowl":
        rec.dispatch(
            "defer",
            {},
            "reject_unsupported_instruction",
            {},
            lambda: {"status": "refused", "reason": "unsupported_request"},
        )
        return
    site = "counter plate"
    arm = Panda.calibrate(obs["proprioception"])
    fixes = []
    for label, role in ((item, "payload"), (site, "destination")):
        value = rec.native(
            "locate",
            {"query": label},
            "localize_" + role,
            {"camera": "agentview", "request_grounding": label},
        )
        if value["status"] != "success":
            return
        fixes.append(value)
    plan_id = rec.turn
    plan = rec.dispatch(
        "plan",
        {"payload": item, "destination": site},
        "plan_pick_place",
        {"detections": [plan_id - 2, plan_id - 1]},
        lambda: _plan(item, site, *fixes),
    )
    if plan["status"] != "success":
        return
    for index, stage in enumerate(plan["targets"]):
        phase = stage["phase"]
        args = stage["command"]
        move = "position" in args
        reachable = True
        if move:
            measured = observe()["proprioception"]
            target = {k: args[k] for k in ("position", "quaternion_wxyz")}
            result = rec.dispatch(
                "solve_ik",
                target,
                "check_" + phase,
                {"plan_index": index, "collision_scope": "none"},
                lambda: arm.preview(measured, **target),
                parent=plan_id,
            )
            reachable = result["status"] == "success"
        signal = _signal(tick(), horizon, True, reachable)
        decision = choose(signal)
        facts = {"signal": signal, "choice": decision, "plan_index": index, "phase": phase}
        if decision != "commit":
            rec.dispatch(
                "defer",
                {},
                "seek_new_plan",
                facts,
                lambda: {"status": "refused", "reason": "no_safe_commit"},
                parent=plan_id,
            )
            return
        name = "move_to_pose" if move else "set_gripper"
        command_id = rec.turn
        result = rec.native(name, args, "execute_" + phase, facts, parent=plan_id)
        if result["status"] != "success":
            return
        measured = result["measurements"]

        def evaluate():
            verdict = inspect_motion(phase, measured)
            return {"status": "success" if verdict == "within_tolerance" else "uncertain", "verdict": verdict}

        monitor = rec.dispatch(
            "monitor",
            {"phase": phase},
            "verify_" + phase,
            {"measurement_id": command_id},
            evaluate,
            parent=command_id,
        )
        if monitor["status"] != "success":
            return
