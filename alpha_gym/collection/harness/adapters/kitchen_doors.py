"""Short contact sweeps on RoboCasa oven, dishwasher and microwave doors.

The public side measures the panel using robot cameras. The expert uses its
own hinge estimate and checks alternate contact points in a detached model.
Coordinates in this module are always in the current arm base.
"""

from __future__ import annotations

import math

import numpy as np

from . import (
    kitchen_appliance,
    kitchen_burner,
    kitchen_counter_door,
    kitchen_mechanism,
    kitchen_oven_dial,
    kitchen_pull,
    kitchen_slide,
    kitchen_temperature,
)
from .mobile_kitchen import _points

INSTRUCTIONS = {
    **dict.fromkeys(kitchen_temperature.INSTRUCTIONS, kitchen_temperature.GOAL),
    **kitchen_appliance.INSTRUCTIONS,
    **kitchen_mechanism.INSTRUCTIONS,
    **kitchen_oven_dial.INSTRUCTIONS,
    kitchen_counter_door.INSTRUCTION: kitchen_counter_door.OPEN,
    **dict.fromkeys(kitchen_burner.INSTRUCTIONS, kitchen_burner.ON),
    "fully close the fridge drawer": kitchen_slide.CLOSE,
    "fully open the fridge drawer": kitchen_slide.OPEN,
    "open the oven door": "oven_open",
    "open the dishwasher door": "dishwasher_open",
    "close the microwave door": "microwave_closed",
    "close the oven door": "oven_closed",
    "close the dishwasher door": "dishwasher_closed",
    "turn off the sink faucet": "faucet_off",
    "turn the sink spout to the left": "spout_turned",
    "turn the sink spout to the right": "spout_turned",
}
QUERIES = {
    kitchen_temperature.GOAL: kitchen_temperature.QUERY,
    **kitchen_appliance.QUERIES,
    **kitchen_mechanism.QUERIES,
    **kitchen_oven_dial.QUERIES,
    kitchen_counter_door.OPEN: kitchen_counter_door.QUERY,
    kitchen_burner.ON: kitchen_burner.ROW,
    kitchen_slide.CLOSE: kitchen_slide.QUERY,
    kitchen_slide.OPEN: kitchen_slide.RIM,
    "oven_open": "oven door handle",
    "dishwasher_open": "dishwasher door handle",
    "microwave_closed": "open microwave door",
    "oven_closed": "open oven door",
    "dishwasher_closed": "open dishwasher door",
    "faucet_off": "sink faucet lever",
    "spout_turned": "sink spout",
}
PROFILES: dict[str, tuple[str, ...]] = {goal: ("robot_rgbd",) for goal in QUERIES}
PROFILES[kitchen_burner.ON] = ("robot_rgbd", "benchmark_rgb")
PROFILES[kitchen_oven_dial.TIMER] = ("robot_rgbd", "benchmark_rgb")
PROFILES[kitchen_counter_door.OPEN] = ("robot_rgbd", "benchmark_rgb")
for _goal in (*kitchen_appliance.QUERIES, *kitchen_mechanism.QUERIES):
    PROFILES[_goal] = ("robot_rgbd", "benchmark_rgb")


def request(text):
    return INSTRUCTIONS.get(" ".join(text.lower().split()).rstrip("."))


def path(goal):
    if goal == kitchen_counter_door.OPEN:
        return kitchen_counter_door.PATH
    if goal in kitchen_oven_dial.QUERIES:
        return kitchen_oven_dial.PATH
    if goal in kitchen_appliance.QUERIES:
        return kitchen_appliance.path(goal)
    if goal == kitchen_burner.ON:
        return kitchen_burner.PATH
    if goal == kitchen_slide.OPEN:
        return ("move_base", "locate", *("move_to_pose",) * kitchen_slide.OPEN_LENGTH)
    length = {
        kitchen_temperature.GOAL: max(len(kitchen_temperature.offsets(t)) for t in ("hot", "cold")),
        "faucet_off": 4,
        "spout_turned": 7,
        kitchen_slide.CLOSE: kitchen_slide.LENGTH,
        **kitchen_pull.LENGTHS,
        **kitchen_mechanism.LENGTHS,
    }.get(goal, 12)
    return ("locate", *("move_to_pose",) * length)


def spout_side(instruction):
    if request(instruction) != "spout_turned":
        raise ValueError("ambiguous_spout_direction")
    return instruction.lower().strip().rstrip(".").split()[-1]


def spout_arc(pivot, side, *, radius=None, pitch=None, yaw=None, lead=None):
    """Push at the crown from the opposite side, leaving the mixer lever free."""
    x, y, z = map(float, pivot)
    if side not in ("left", "right") or not np.isfinite([x, y, z]).all():
        raise ValueError("invalid_spout")
    sign = 1 if side == "left" else -1
    low = z < 0.444
    if low:
        # On a low, straight pipe, keep the housing outside the basin and
        # contact near the outlet where the available moment arm is longer.
        z -= 0.009
    if radius is None:
        radius = 0.182 if low else 0.125
    if pitch is None:
        pitch = -0.57 if low else -0.95
    if yaw is None:
        yaw = sign * 1.57 if low else 0.0
    if lead is None:
        lead = 0.008 if low else 0.026
    y0 = y - sign * 0.101
    yield [x - radius - 0.061, y0, z + 0.071], pitch, yaw, 58, 0.0
    yield [x - radius, y0, z], pitch, yaw, 48, 0.0
    for a in np.linspace(0.0, 0.88, 5):
        dx = radius - 0.048 * min(0.785, a) if low else radius * np.cos(a)
        dy = radius * np.sin(a) - lead + (0.015 if low and a > 0 else 0.0)
        yield (
            [x - dx, y + sign * dy, z],
            pitch,
            yaw,
            22,
            -sign * min(0.785, float(a)),
        )


def sweep(goal, pivot, angle, *, radius=None, pitch=None, yaw=0.0, lateral=None):
    """Sample the approach and arc. A waypoint is not evidence of closure."""
    x, y, z = map(float, pivot)
    if not np.isfinite([x, y, z, angle]).all():
        raise ValueError("invalid_hinge")
    if goal == "microwave_closed":
        r = 0.24 if radius is None else radius
        pitch = -math.pi / 2 if pitch is None else pitch
        h = z - 0.097
        behind = y + 0.145
        # Slip underneath the open panel to reach its exterior face.
        for position, steps in (
            ([x - r, 0.09, h - 0.25], 50),
            ([x - r, behind, h - 0.25], 65),
            ([x - r, behind, h], 46),
        ):
            yield position, pitch, yaw, steps, angle
        for a in np.linspace(angle - 0.19, 0.14, 9):
            yield [x + r * math.sin(a), y - r * math.cos(a), h], pitch, yaw, 18, float(np.clip(a, angle, 0))
    elif goal in ("dishwasher_closed", "oven_closed"):
        dishwasher = goal == "dishwasher_closed"
        compact = dishwasher and z > -0.555
        # Deep ovens have a longer lip. Leave clearance for the fingers
        # until the hand is underneath it. The teacher samples its own radii.
        visual_oven = not dishwasher and radius is None
        deep = visual_oven and z < -0.252
        stop = -0.11 if dishwasher and radius is None else -0.06
        r = radius
        if r is None:
            r = (0.477 if compact else 0.625) if dishwasher else (0.39 if deep else 0.36)
        if pitch is None:
            pitch = -1.30 if dishwasher else (-1.08 if deep else -0.89)
        if lateral is None:
            lateral = 0.194 if dishwasher else 0.139
        yy = y - math.copysign(lateral, y)
        ax = x - r * math.sin(angle) - 0.113
        if deep:
            ax -= 0.054
        az = z + r * math.cos(angle) - 0.06
        for position, steps in (
            ([0.23, yy, 0.40], 65),
            ([ax, yy, 0.245], 65),
            ([ax - (0.04 if dishwasher else 0), yy, az], 40 if dishwasher else (80 if deep else 65)),
        ):
            yield position, pitch, yaw, steps, angle
        for index, a in enumerate(np.linspace(angle, stop, 9)):
            advance = 0.002 + 0.012 * index / 8 if dishwasher else 0.0
            position = [x - r * math.sin(a) - 0.043 + advance, yy, z + r * math.cos(a) - 0.018]
            steps = 22
            if deep and index == 0:
                position[0] -= 0.035
                position[2] -= 0.030
                steps = 38
            elif visual_oven and index >= 6:
                # The hand compresses the gasket near the end of the arc.
                position[0] += (index - 5) * 0.016
                steps = 32
            elif deep:
                steps = 28
            yield position, pitch, yaw, steps, float(max(a, 0))
    elif goal == "faucet_off":
        pitch = -1.27 if pitch is None else pitch
        reach = 0.006 if lateral is None else lateral
        h = (0.034 if z < 0.255 else 0.053) if radius is None else radius
        for dx, dy, dz, steps in (
            (-0.175, -0.11, 0.139, 60),
            (reach, -0.115, h, 60),
            (reach, -0.038, h, 30),
            (reach, 0.037, h, 28),
        ):
            yield [x + dx, y + dy, z + dz], pitch, yaw, steps, angle
    else:
        raise ValueError("unknown_contact_target")


def _mode(values, lo, hi):
    n = round((hi - lo) / 0.01)
    counts, edges = np.histogram(values, bins=n, range=(lo, hi))
    if counts.max() < 35:
        raise ValueError("missing_fixture_edge")
    peak = edges[np.argmax(counts)] + 0.005
    return float(np.median(values[abs(values - peak) < 0.012]))


def _microwave(cloud):
    x, y, z = cloud.T
    tall = cloud[(x > -0.34) & (x < 0.285) & (y > 0.122) & (y < 0.63) & (z > 0.475) & (z < 1.17)]
    if len(tall) < 260:
        raise ValueError("missing_open_panel")
    lower, upper = np.quantile(tall[:, 2], [0.02, 0.98])
    if not 0.22 < upper - lower < 0.68 or np.ptp(tall[:, 0]) < 0.24:
        raise ValueError("incomplete_panel")
    lateral = float(np.quantile(tall[:, 1], 0.73)) + 0.025
    surface = x[(x > 0.19) & (x < 0.59) & (y < -0.1) & (y > -0.57) & (z > lower + 0.028) & (z < upper)]
    front = _mode(surface, 0.19, 0.59)
    return np.array([front + 0.014, lateral, lower + 0.185]), -1.535


def _lower(cloud, goal):
    from .kitchen_panels import lower_panel

    return lower_panel(cloud, oven=goal == "oven_closed")


def _lever(cloud):
    """Separate the raised faucet from broad walls and the shelf over the sink."""
    from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    x, y, z = cloud.T
    region = cloud[(x > 0.53) & (x < 0.83) & (z > 0.248) & (z < 0.545) & (abs(y) < 0.515)]
    for dim in (0, 1):
        centres, counts = np.unique(np.rint(region[:, dim] * 100), return_counts=True)
        for centre in centres[counts > 400]:
            plane = abs(region[:, dim] - 0.01 * centre) < 0.011
            if plane.any() and np.ptp(region[plane, 1 - dim]) > 0.19:
                region = region[~plane]
    if not 65 <= len(region) <= 5500:
        raise ValueError("faucet_not_visible")
    region = np.unique(np.rint(region / 0.003), axis=0) * 0.003
    tree = cKDTree(region)
    _, labels = connected_components(tree.sparse_distance_matrix(tree, 0.016), directed=False)
    candidates = []
    for label, count in enumerate(np.bincount(labels)):
        if count < 65:
            continue
        part = region[labels == label]
        lo, hi = np.quantile(part, [0.02, 0.98], axis=0)
        if lo[2] > 0.277 or hi[2] < 0.355 or hi[0] < 0.63 or not 0.04 < hi[1] - lo[1] < 0.205:
            continue
        # The control is on the negative-y side of the upright, including
        # on short-stem mixers. The tip can be hidden behind the spout.
        stem = part[(part[:, 2] < 0.35) & (part[:, 0] > hi[0] - 0.055)]
        if len(stem) < 12:
            continue
        side = np.quantile(stem[:, 1], 0.025)
        short = hi[1] - lo[1] < 0.102
        candidates.append(
            [
                np.quantile(stem[:, 0], 0.955) - 0.002,
                side + (0.020 if short else 0.034),
                0.25 if short else 0.263,
            ]
        )
    if len(candidates) != 1:
        raise ValueError("ambiguous_faucet")
    return np.asarray(candidates[0]), 0.46


def _pipe_section(cloud):
    """Fit a narrow elevated pipe when the lever is outside both camera views."""
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    x, y, z = cloud.T
    crop = cloud[(x > 0.38) & (x < 0.8) & (abs(y) < 0.5) & (z > 0.365) & (z < 0.645)]
    if not 25 <= len(crop) <= 12000:
        raise ValueError("spout_not_visible")
    pts = np.unique(np.round(crop / 0.003), axis=0) * 0.003
    tree = cKDTree(pts)
    _, labels = connected_components(tree.sparse_distance_matrix(tree, 0.023), directed=False)
    choices = []
    for label, n in enumerate(np.bincount(labels)):
        if n < 25 or n > 540:
            continue
        part = pts[labels == label]
        lo, hi = np.quantile(part, [0.015, 0.985], axis=0)
        if not (
            0.085 < hi[0] - lo[0] < 0.29
            and 0.416 < lo[0] < 0.64
            and hi[0] > 0.565
            and hi[1] - lo[1] < 0.046
            and abs(lo[1]) < 0.45
        ):
            continue
        anchor = max(hi[0], lo[0] + 0.17)
        # Where only the tip is visible, look below the pipe for the
        # vertical shaft before extrapolating a nominal length.
        stem = cloud[
            (abs(y - np.median(part[:, 1])) < 0.026)
            & (x > max(0.62, hi[0] - 0.025))
            & (x < min(0.805, hi[0] + 0.13))
            & (z > 0.287)
            & (z < 0.365)
        ]
        if len(stem) > 10 and np.ptp(stem[:, 2]) > 0.042 and np.ptp(stem[:, 0]) < 0.065:
            anchor = float(np.quantile(stem[:, 0], 0.80))
        crown = part[(part[:, 0] > anchor - 0.155) & (part[:, 0] < anchor - 0.07)]
        if len(crown) < 10:
            continue
        lateral, h = np.median(crown[:, 1:], axis=0)
        choices.append(np.array([anchor, lateral, h - (0.03 if h < 0.46 else 0.019)]))
    if len(choices) != 1:
        raise ValueError("ambiguous_spout")
    return choices[0], 0.0


def _spout(cloud):
    """Use the mixer stem to isolate the horizontal section above the basin."""
    try:
        lever, _ = _lever(cloud)
    except ValueError:
        return _pipe_section(cloud)
    x, y, z = cloud.T
    arc = cloud[
        (x > lever[0] - 0.158)
        & (x < lever[0] - 0.074)
        & (z > 0.365)
        & (z < 0.68)
        & (y > lever[1] + 0.006)
        & (y < lever[1] + 0.128)
    ]
    if len(arc) < 12 or np.ptp(arc[:, 0]) < 0.028:
        raise ValueError("spout_not_visible")
    lateral, height = np.median(arc[:, 1:], axis=0)
    if np.quantile(np.abs(arc[:, 1] - lateral), 0.85) > 0.022:
        raise ValueError("oblique_or_occluded_spout")
    return np.array([lever[0], lateral, height - (0.030 if height < 0.46 else 0.019)]), 0.0


def locate(obs, query, *, profile="robot_rgbd"):
    goal = request(obs["instruction"])
    if goal == kitchen_burner.ON:
        return kitchen_burner.locate(obs, query, profile=profile)
    if goal is None or query != QUERIES[goal]:
        return dict(status="refused", reason="inconsistent_fixture")
    try:
        if profile not in PROFILES[goal]:
            return dict(status="unsupported", reason="onboard_depth_required")
        if profile == "benchmark_rgb":
            from . import kitchen_rgb

            try:
                views = kitchen_rgb.images(obs["cameras"])
            except (KeyError, ValueError):
                return dict(status="unsupported", reason="fixed_stereo_rgb_required")
            if goal in kitchen_appliance.QUERIES:
                return kitchen_appliance.stereo(views, goal)
            if goal in kitchen_mechanism.QUERIES:
                return kitchen_mechanism.stereo(views, goal)
            if goal in kitchen_oven_dial.QUERIES:
                return kitchen_oven_dial.locate(goal, views=views)
            if goal == kitchen_counter_door.OPEN:
                return kitchen_counter_door.locate(views=views)
            return dict(status="unsupported", reason="onboard_depth_required")
        cameras = [obs["cameras"]["robot0_agentview_" + side] for side in ("left", "right")]
        if any(v.get("frame") not in ("base", "robot_base") for v in cameras):
            return dict(status="unsupported", reason="onboard_depth_required")
        cloud = np.concatenate([_points(v, obs["proprioception"]) for v in cameras])
        if goal in kitchen_oven_dial.QUERIES:
            return kitchen_oven_dial.locate(goal, cloud=cloud)
        if goal == kitchen_counter_door.OPEN:
            return kitchen_counter_door.locate(cloud=cloud)
        if goal == kitchen_temperature.GOAL:
            stem, _ = _lever(cloud)
            return kitchen_temperature.locate(cloud, stem, kitchen_temperature.target(obs["instruction"]))
        if goal in kitchen_appliance.QUERIES:
            return kitchen_appliance.locate(cloud, goal)
        if goal in kitchen_mechanism.QUERIES:
            images = [view["rgb"] for view in cameras] if all("rgb" in v for v in cameras) else None
            return kitchen_mechanism.locate(cloud, goal, images=images)
        if goal in (kitchen_slide.CLOSE, kitchen_slide.OPEN):
            return kitchen_slide.estimate(cloud, opening=goal == kitchen_slide.OPEN)
        if goal in kitchen_pull.GOALS:
            return kitchen_pull.estimate(cloud, goal)
        if goal == "microwave_closed":
            pivot, angle = _microwave(cloud)
        elif goal == "faucet_off":
            pivot, angle = _lever(cloud)
        elif goal == "spout_turned":
            pivot, angle = _spout(cloud)
        else:
            pivot, angle = _lower(cloud, goal)
        if not np.isfinite(pivot).all() or not 0.18 <= pivot[0] <= 0.9 or abs(pivot[1]) > 0.85:
            raise ValueError("invalid_hinge")
        return dict(
            status="success",
            frame="robot_base",
            position=pivot.tolist(),
            angle_rad=angle,
            method="fixture_surface_v1",
        )
    except (KeyError, ValueError, np.linalg.LinAlgError) as exc:
        return dict(status="uncertain", reason=str(exc))


def close(ctx, goal):
    if goal == kitchen_counter_door.OPEN:
        return kitchen_counter_door.perform(ctx)
    if goal in kitchen_oven_dial.QUERIES:
        return kitchen_oven_dial.perform(ctx, goal)
    if goal in kitchen_appliance.QUERIES:
        return kitchen_appliance.perform(ctx, goal)
    if goal == kitchen_burner.ON:
        return kitchen_burner.perform(ctx)
    if goal == kitchen_slide.OPEN:
        clearance = ctx.call("move_base", dx=-kitchen_slide.RETREAT, dy=0.0, dyaw=0.0)
        if clearance["status"] != "success":
            return clearance["status"]
    estimate = ctx.call("locate", query=QUERIES[goal])
    if estimate["status"] != "success":
        return estimate["status"]
    if estimate.get("frame") != "robot_base":
        return "refused"
    if goal == kitchen_temperature.GOAL:
        return kitchen_temperature.perform(ctx, estimate)
    if goal in kitchen_mechanism.QUERIES:
        return kitchen_mechanism.perform(ctx, goal, estimate)
    if goal == kitchen_slide.CLOSE:
        return kitchen_slide.perform(ctx, estimate)
    if goal == kitchen_slide.OPEN:
        return kitchen_slide.pull(ctx, estimate)
    if goal in kitchen_pull.GOALS:
        return kitchen_pull.perform(ctx, goal, estimate)
    route = (
        spout_arc(estimate["position"], spout_side(ctx.obs["instruction"]))
        if goal == "spout_turned"
        else sweep(goal, estimate["position"], estimate["angle_rad"])
    )
    for index, (point, pitch, yaw, steps, _) in enumerate(route):
        receipt = ctx.call(
            "move_to_pose",
            position=point,
            yaw=yaw,
            pitch=pitch,
            closed=True,
            steps=steps,
            tolerance=0.004 if goal == "oven_closed" else 0.009,
        )
        if receipt["status"] == "success":
            continue
        # The hand can lag the entry as it rounds the near edge of a cabinet.
        # Stop a blocked or departing sweep. Never declare success here.
        margin = 0.32 if index < 2 and goal != "faucet_off" else 0.12
        if (
            receipt.get("reason") != "pose_not_reached"
            or receipt["position_error_m"] > margin
            or receipt["rotation_error_rad"] > 0.6
        ):
            return receipt["status"]
    return "uncertain"
