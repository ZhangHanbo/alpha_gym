"""Training-only BEHAVIOR telemetry. No OmniGibson imports on the client."""

from __future__ import annotations

import numpy as np

from alpha_gym.simulations.isaac.behavior_challenge.training import SCHEMA, _array
from alpha_gym.simulations.isaac.behavior_challenge.training import snapshot as snapshot

from ..util import digest


def validate(case, info):
    data = info.get("training_snapshot", {})
    identity = dict(task=case.task_id, split=case.split, instance=case.instance)
    if (
        case.split != "train"
        or case.task_id != "turning_on_radio"
        or data.get("schema") != SCHEMA
        or data.get("case") != identity
        or data.get("step") != info["control_step"]
    ):
        raise ValueError("Missing or stale training snapshot")
    if (
        any(_array(data[k]).shape != (3,) for k in ("radio", "button", "base"))
        or type(data["on"]) is not bool
        or (not data["step"] and _array(data["serialized"]).shape != (32,))
        or (data["step"] and any(_array(data["fingers"][arm]).shape != (2, 3) for arm in ("left", "right")))
    ):
        raise ValueError("Incomplete BEHAVIOR state")
    return data


def audit_radio(case, world):
    return dict(
        fingerprint=digest({k: np.round(world[k], 4) for k in ("radio", "button", "base")}),
        safe=case.split == "train" and not world["on"],
        scope="train_radio",
    )


def routes(world):
    """Geometric approach hypotheses. IK and toggle dynamics require an actual trial."""
    button = np.asarray(world["button"])
    offset = button - np.asarray(world["radio"])
    length = np.linalg.norm(offset)
    if length < 0.005 or world["on"]:
        return []
    normal = offset / length
    return [
        dict(
            moves=[
                dict(
                    operator="press",
                    object="radio_switch",
                    arm=arm,
                    button=button.tolist(),
                    direction=(-normal).tolist(),
                    source=(button + 0.075 * normal).tolist(),
                    target=(button - 0.014 * normal).tolist(),
                )
            ],
            scope="geometry_only",
            pending=["base", "ik", "collisions", "native_goal"],
        )
        for arm in ("left", "right")
    ]


def execute(witness, env, observe):
    """Refine a reset hypothesis with measured base, button and joint feedback.

    Keep base displacements local. If the target is across the room, the model
    disagrees with joint feedback, or contact stalls, yield no further motion.
    The outer episode loop alone checks the official goal and terminates.
    """
    import math

    from ..harness.adapters.r1pro_kinematics import forward, solve

    (move,) = witness["moves"]
    arm = move["arm"]
    if move["operator"] != "press" or arm not in {"left", "right"} or env.case.split != "train":
        raise ValueError("Unregistered radio action")
    if not np.allclose(move["button"], observe()["button"], atol=1e-5, rtol=0):
        raise ValueError("Stale switch pose")
    spec = env.mobile_control_spec
    dt = spec["control_dt"]
    if not 0.005 <= dt <= 0.1:
        raise ValueError("Invalid R1Pro control period")
    grip = {arm: spec["arms"][arm]["closed_width_m"]}
    side = 1 if arm == "left" else -1
    joints, hand, command = (
        (slice(3, 10), slice(17, 20), slice(7, 14))
        if side == 1
        else (slice(28, 35), slice(42, 45), slice(15, 22))
    )

    def view():
        world = observe()
        _, sample = env._backend._control_sample()
        base = np.asarray(sample["world_from_base"])
        if not np.allclose(base[:3, 3], world["base"], atol=1e-4, rtol=0):
            raise ValueError("Stale base measurement")
        button = base[:3, :3].T @ (world["button"] - base[:3, 3])
        away = base[:3, :3].T @ (world["button"] - world["radio"])
        direction = -away / max(float(np.linalg.norm(away)), 1e-6)
        return button, direction

    # Approach with the selected shoulder, avoiding a cross-body reach.
    for tick in range(85):
        button, direction = view()
        delta = button[:2] - [0.65, side * 0.19]
        distance = float(np.linalg.norm(delta))
        if distance < 0.024:
            break
        if distance > 0.63 or tick == 84:
            return
        base_step = delta * min(0.18, spec["base_step_m"] * 0.7 / distance)
        yield "align_base", env.encode_mobile_action(base_delta=[*base_step, 0.0], gripper_widths=grip)
    # The radial point on the enclosure may be above the front face. Bias
    # the direction toward the open half-space in front of the robot.
    incoming = 0.6 * direction + np.array([0.32, 0.0, -0.24])
    if np.linalg.norm(incoming) < 0.05:
        return
    incoming /= np.linalg.norm(incoming)
    for phase, offset in (("lift", None), ("approach", -0.092), ("press", 0.011)):
        position = None
        goal = None
        best, stall = np.inf, 0
        for tick in range(100):
            button, _ = view()
            state = np.asarray(env.observe()["proprioception"])
            q = state[joints]
            expected, axis = forward(state[53:57], q, arm)
            if np.linalg.norm(expected - state[hand]) > 0.012:
                raise ValueError("R1Pro kinematics mismatch")
            tip = state[hand] + 0.018 * axis
            target = (
                button + offset * incoming
                if offset is not None
                else np.array([0.29, side * 0.33, min(1.05, button[2] + 0.07)])
            )
            if np.linalg.norm(target - tip) < 0.005 or (offset is None and target[2] < tip[2]):
                break
            if goal is None or position is None or np.linalg.norm(position - target) > 0.006:
                goal = solve(
                    state[53:57], q, arm, target, direction=incoming if offset is not None else None, tip=True
                )
                if goal is None:
                    return
                position = target
            error = goal - q
            norm = float(np.linalg.norm(error))
            if norm < best - 0.002:
                best, stall = norm, tick
            if tick - stall >= 16 or tick == 99:
                return
            action = env.encode_mobile_action(gripper_widths=grip).copy()
            limit = 0.020 if phase == "press" else 0.058
            action[command] = q + error * min(1.0, limit / max(abs(error).max(), 1e-6))
            yield phase, action
    for _ in range(math.ceil(0.15 / dt) + 2):
        yield "sustain_contact", env.encode_mobile_action(gripper_widths=grip)
