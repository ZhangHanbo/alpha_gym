"""Visual counter transfers for bowls, bottles, plates and cheese.

Every sensor fix is made before movement. The public controller only has
language, RGB patches and measured gripper feedback. Name and placement
restrictions keep a request for pushing, or for two effects, out of this plan.
"""

from __future__ import annotations

import re

import numpy as np

from .libero_setting import _point

# Requests use a physical name that also identifies a visual detector.
PAYLOADS = {
    "bowl": "counter bowl",
    "black bowl": "counter bowl",
    "middle black bowl": "middle black bowl",
    "white bowl": "white bowl",
    "wine bottle": "wine bottle",
    "cream cheese": "cheese packet",
    "plate": "counter plate",
}
SITES = {
    "stove": "burner surface",
    "top of cabinet": "cabinet surface",
    "top of drawer": "cabinet surface",
    "rack": "rack surface",
    "wine rack": "rack surface",
    "bowl": "counter bowl",
    "plate": "counter plate",
}
TRANSFER = {
    "stack black bowl at front on black bowl in middle": ("front black bowl", "middle black bowl"),
    "stack middle black bowl on back black bowl": ("middle black bowl", "rear black bowl"),
    "pick up black bowl on left and put it in tray": ("left serving bowl", "tray"),
    "put white bowl to right of plate": ("white bowl", "right of plate"),
}
QUERIES = frozenset(
    (
        *PAYLOADS.values(),
        *SITES.values(),
        "front black bowl",
        "rear black bowl",
        "left serving bowl",
        "right serving bowl",
        "shelf surface",
    )
)
PATH = (
    "locate",
    "locate",
    "move_to_pose",
    "move_to_pose",
    "set_gripper",
    *("move_to_pose",) * 3,
    "set_gripper",
    "move_to_pose",
)


def requested(instruction):
    text = " ".join(w for w in instruction.lower().strip().rstrip(".").split() if w != "the")
    if text in TRANSFER:
        return TRANSFER[text]
    match = re.fullmatch(r"(?:put|place) (.+?) (?:on|inside|in) (.+)", text)
    if not match or match[1] not in PAYLOADS or match[2] not in SITES:
        return None
    item, destination = PAYLOADS[match[1]], SITES[match[2]]
    if item in ("middle black bowl", "counter bowl") and destination not in (
        "cabinet surface",
        "burner surface",
    ):
        return None
    if item == "white bowl" and destination == "cabinet surface":
        destination = "shelf surface"
    if item == destination:
        return None
    return item, destination


def plate_source(instruction):
    """Resolve only an isolated bowl-to-plate request with no prerequisite."""
    text = " ".join(instruction.lower().split()).rstrip(".")
    match = re.fullmatch(r"(?:put|place) the (.+) on (?:top of )?the plate", text)
    if match is None:
        return None
    return {
        "bowl": "counter bowl",
        "black bowl": "counter bowl",
        "black bowl at the front": "front black bowl",
        "black bowl at the back": "rear black bowl",
        "middle black bowl": "middle black bowl",
    }.get(match[1])


def _grip(item, src, source):
    if item == "wine bottle":
        return 0.0, 0.129
    if item == "cheese packet":
        return 0.0, 0.0034
    if item == "counter plate":
        return 0.056, 0.010
    if item == "white bowl":
        return (0.035 if src[2] > 1.0 else -0.035), 0.022
    side = -1 if item == "front black bowl" or src[0] > 0.01 else 1
    radius = source.get("radius_m", 0.047)
    if not 0.038 <= radius <= 0.075:
        raise ValueError("invalid_visual_radius")
    return (side * 0.064, 0.043) if radius > 0.058 else (side * 0.047, 0.030)


def _release(item, site, ref):
    target = ref.copy()
    if site == "burner surface":
        target[2] += 0.065
        if ref[1] < 0:
            target[:2] += [0.044, 0.008]
    elif site in ("cabinet surface", "shelf surface"):
        target[2] += 0.027
        if ref[0] < -0.33:
            target[0] += 0.065
        elif item == "wine bottle":
            target[:2] += [-0.030, 0.014]
    elif site == "rack surface":
        target += [0.038, 0.0, 0.027]
    elif site == "right of plate":
        target += [0.0, 0.105, 0.025]
    elif site == "counter plate":
        target[2] += 0.020
    elif site == "tray":
        target[2] += 0.081
    elif "bowl" in site:
        target[2] += 0.103 if item == "cheese packet" else 0.066
    else:
        raise ValueError("unknown_counter_target")
    return target


def trajectory(item, site, source, anchor):
    src, ref = _point(source), _point(anchor)
    if np.linalg.norm(src - ref) < 0.055 or not 0.38 < min(src[2], ref[2]) <= max(src[2], ref[2]) < 1.2:
        raise ValueError("incompatible_landmarks")
    y, z = _grip(item, src, source)
    grip = src + [0, y, z]
    landing = _release(item, site, ref) + [0, y, z]
    high = max(grip[2] + 0.14, landing[2] + (0.049 if item == "wine bottle" else 0.068))
    if site == "burner surface" and ref[1] < 0:
        high = max(high, ref[2] + 0.325)
    approach = 0.154 if y < 0 and src[2] < 1.0 else 0.115
    return (
        ("approach", grip + [0, 0, approach], "open", 60, 0.037),
        ("descend", grip, "open", 60, 0.022),
        ("pinch", None, "closed", 12, 0.0),
        ("lift", np.r_[grip[:2], high], "closed", 60, 0.029),
        ("transport", np.r_[landing[:2], high], "closed", 60, 0.036),
        ("lower", landing, "closed", 60, 0.035),
        ("release", None, "open", 13, 0.0),
        ("retreat", np.r_[landing[:2], high], "open", 60, 0.032),
    )


def place(ctx):
    request = requested(ctx.obs["instruction"])
    if not request:
        return "unsupported"
    item, dest = request
    source = ctx.call("locate", query=item)
    if source["status"] != "success":
        return source["status"]
    anchor = ctx.call("locate", query="counter plate" if dest == "right of plate" else dest)
    if anchor["status"] != "success":
        return anchor["status"]
    try:
        stages = trajectory(item, dest, source, anchor)
    except ValueError:
        return "uncertain"
    for phase, position, grip, budget, speed in stages:
        result = ctx.adapter.stage(phase, position, [0.0, 1.0, 0.0, 0.0], grip, budget, speed)
        if result["status"] != "success":
            return result["status"]
        if phase in ("lift", "transport") and not 0.002 <= result["measurements"]["gripper_width_m"] <= 0.068:
            return "uncertain"
    return "uncertain"
