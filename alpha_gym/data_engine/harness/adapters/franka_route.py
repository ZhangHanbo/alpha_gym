"""Public RGB routing for the single largest-block, left-target Franka task."""

from __future__ import annotations

import numpy as np

from ...util import encode
from .franka import Franka
from .franka_vision import locate

ROUTES = ("direct_left", "stage_right")
INSTRUCTION = "move the largest 1 blocks to the left target zone."


def _abstain(reason):
    return dict(tool="abstain", reason=reason)


def _visible(scene):
    return [b for b in scene["blocks"] if b["xy"][1] > 0.06]


def _target(scene):
    return (np.asarray(scene["pads"]["left"]) + [0.09, -0.055]).tolist()


def _select(rgb, tool=None, xy=None):
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[-1] != 3
        or not rgb.size
    ):
        return _abstain("invalid_rgb")
    scene = locate({"rgb": rgb}, "benchmark_rgb")
    if scene["status"] != "success":
        return _abstain(scene.get("reason", "localization_failed"))
    candidates = _visible(scene)
    if not candidates or "left" not in scene["pads"]:
        return _abstain("object_not_visible")
    if tool is None:
        source = max(candidates, key=lambda b: b["size"])
        tool = "stage_right" if source["xy"][0] > 0.03 else "direct_left"
    else:
        source = min(candidates, key=lambda b: np.linalg.norm(np.subtract(b["xy"], xy)))
    return dict(tool=tool, source=source, target=_target(scene))


def choose(rgb: np.ndarray) -> dict:
    """The RGB teacher applies the same selector and crossing threshold as Franka._program."""
    return _select(rgb)


def bind(rgb: np.ndarray, tool: str, xy) -> dict:
    """Ground a prediction, preserving both route errors and wrong-object selections."""
    if not isinstance(tool, str) or tool not in ROUTES:
        return _abstain("invalid_route")
    try:
        point = np.asarray(xy)
        if point.shape != (2,) or point.dtype.kind not in "iuf" or not np.isfinite(point).all():
            return _abstain("invalid_xy")
    except (TypeError, ValueError, OverflowError):
        return _abstain("invalid_xy")
    return _select(rgb, tool, point)


def execute(ctx, decision) -> dict:
    """Check the current public scene. Never change a supplied route or infer a better object."""
    if ctx.profile != "benchmark_rgb" or ctx.obs.get("instruction") != INSTRUCTION:
        return dict(status="refused", reason="instruction_or_profile_mismatch")
    if not isinstance(decision, dict) or not isinstance(decision.get("tool"), str):
        return dict(status="refused", reason="invalid_decision")
    tool = decision["tool"]
    if tool == "abstain":
        return dict(status="uncertain", reason="abstained")
    if tool not in ROUTES or set(decision) != {"tool", "source", "target"}:
        return dict(status="refused", reason="invalid_decision")
    scene = ctx.call("locate")
    if scene["status"] != "success":
        return scene
    if "left" not in scene["pads"]:
        return dict(status="uncertain", reason="target_not_visible")
    target = _target(scene)
    try:
        key = encode(decision)
    except (TypeError, ValueError, OverflowError):
        return dict(status="refused", reason="invalid_decision")
    for block in _visible(scene):
        if key == encode(dict(tool=tool, source=block, target=target)):
            break
    else:
        return dict(status="refused", reason="decision_not_grounded")

    # Reuse the registered plan_motion → execute_trajectory → check_placement sequence.
    # Each call goes through ctx.call, including the check's fresh locate. EpisodeEnd propagates.
    controller = Franka(ctx)
    if tool == "stage_right":
        staged = controller._move(block, [0.0, -0.035], "right")
        if staged["status"] != "success":
            return staged
        block = staged["block"]
    return controller._move(block, target, "left")
