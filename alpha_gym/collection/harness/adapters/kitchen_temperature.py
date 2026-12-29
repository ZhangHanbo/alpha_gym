"""Visual control of the two-axis sink lever in the robot base frame."""

from __future__ import annotations

import math

import numpy as np

GOAL = "temperature_adjusted"
QUERY = "faucet temperature lever"
METHOD = "lever_tip_rgbd_v1"
INSTRUCTIONS = {
    f"the water running in the sink is {source}. adjust the faucet handle to run the water {target}. "
    "make sure to keep the water on": target
    for source, target in (("cold", "hot"), ("hot", "cold"))
}


def target(instruction):
    return INSTRUCTIONS.get(" ".join(instruction.lower().split()).rstrip("."))


def valid(receipt):
    point = receipt.get("position")
    return (
        set(receipt) == {"status", "frame", "method", "position"}
        and receipt["status"] == "success"
        and receipt["frame"] == "robot_base"
        and receipt["method"] == METHOD
        and isinstance(point, list)
        and len(point) == 3
        and all(type(x) in (float, int) and math.isfinite(x) for x in point)
        and 0.55 < point[0] < 0.84
        and abs(point[1]) < 0.54
        and 0.252 < point[2] < 0.402
    )


def locate(cloud, stem, direction):
    """Estimate the lever contact band on the outer side of the faucet post."""
    if direction not in ("hot", "cold"):
        raise ValueError("unknown_temperature")
    x, y, z = (cloud - stem).T
    outer = (x > -0.045) & (x < 0.023) & (y > -0.062) & (y < -0.01) & (z > -0.017) & (z < 0.164)
    if outer.sum() < 7:
        raise ValueError("temperature_lever_not_visible")
    edge = np.quantile(y[outer], 0.02)
    band = outer & (y < edge + 0.016)
    if band.sum() < 5 or np.ptp(z[band]) < 0.007:
        raise ValueError("temperature_lever_occluded")
    peak = np.quantile(z[band], 0.98)
    hot = direction == "hot"
    # The short arc touches the back of the lever. The longer forward
    # stroke starts a little farther below the top of the metal bar.
    contact = stem + [-0.003, edge + (0.004 if hot else 0.008), peak - (0.018 if hot else 0.025)]
    if hot and contact[2] < 0.29:
        # On low taps the back of the lever is partly hidden by the
        # counter. Approach nearer the visible top to clear the collar.
        contact[2] += 0.005
    result = dict(status="success", frame="robot_base", method=METHOD, position=contact.tolist())
    if not valid(result):
        raise ValueError("invalid_temperature_lever")
    return result


def offsets(direction):
    """Translations from the working point, with a per-segment budget in control ticks."""
    if direction == "hot":
        # Keep the palm outside the upright and hook the far side of the
        # handle. Pushing laterally on the other axis shuts off the flow.
        return (
            (-0.19, -0.102, 0.103, 62),
            (-0.077, -0.097, 0.038, 59),
            (0.034, -0.054, 0.030, 38),
            (0.033, 0, -0.003, 35),
            (-0.007, 0, 0.001, 16),
            (-0.023, -0.001, -0.002, 16),
            (-0.041, -0.009, -0.003, 22),
        )
    if direction == "cold":
        return (
            (-0.19, -0.096, 0.087, 62),
            (-0.066, -0.08, 0.069, 55),
            (-0.062, 0, 0, 37),
            (0.014, 0, -0.002, 36),
            (0.042, 0, -0.005, 26),
        )
    raise ValueError("unknown_temperature")


def perform(ctx, estimate):
    direction = target(ctx.obs["instruction"])
    if direction is None or not valid(estimate):
        return "refused"
    position = np.array(estimate["position"])
    if direction == "hot":
        # Roll the wrist further when reaching around an off-axis tap.
        roll = 0.90 if position[1] < -0.12 else 0.75
        pitch = (-0.32 if roll > 0.8 else -0.24) if position[2] < 0.295 else -0.55
        yaw = 0.0
    else:
        roll, pitch, yaw = 0.0, -1.22, math.pi / 2
    for dx, dy, dz, budget in offsets(direction):
        receipt = ctx.call(
            "move_to_pose",
            position=(position + [dx, dy, dz]).tolist(),
            roll=roll,
            pitch=pitch,
            yaw=yaw,
            steps=budget,
            closed=True,
            tolerance=0.004,
        )
        if receipt.get("status") == "success":
            continue
        if (
            receipt.get("reason") != "pose_not_reached"
            or receipt.get("position_error_m", math.inf) > 0.065
            or receipt.get("rotation_error_rad", math.inf) > 0.42
        ):
            return receipt["status"]
    return "uncertain"
