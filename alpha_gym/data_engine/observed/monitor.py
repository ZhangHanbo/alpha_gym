"""Inspect motion measurements against tolerance requirements."""

import math

_ALLOWED_PHASES = frozenset(
    {
        "approach",
        "descend",
        "pinch",
        "lift",
        "transport",
        "lower",
        "release",
        "retreat",
    }
)
_REQUIRED_KEYS = frozenset({"distance_m", "angle_rad", "gripper_width_m"})


def inspect_motion(phase: str, measurements: dict[str, int | float]) -> str:
    """Classify motion measurements as within tolerance or deviating.

    Raises:
        ValueError: If the phase, keys, or measurements are invalid.
    """
    if not isinstance(phase, str) or phase not in _ALLOWED_PHASES:
        raise ValueError("phase must be an allowed phase")
    if not isinstance(measurements, dict) or set(measurements) != _REQUIRED_KEYS:
        raise ValueError("measurements must have exactly the required keys")

    for key in _REQUIRED_KEYS:
        value = measurements[key]
        if type(value) not in (int, float):
            raise ValueError(f"{key} must be a plain int or float")
        if type(value) is float and not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
        if value < 0:
            raise ValueError(f"{key} must be nonnegative")

    if measurements["distance_m"] > 0.007 or measurements["angle_rad"] > 0.065:
        return "pose_deviation"

    if phase in {"lift", "transport"}:
        width = measurements["gripper_width_m"]
        if width < 0.002 or width > 0.068:
            return "grasp_uncertain"

    return "within_tolerance"
