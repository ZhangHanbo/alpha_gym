"""Strict symbolic sensor-field projection for supported robot profiles."""

_PROFILE_FIELDS: dict[str, frozenset[str]] = {
    "benchmark_rgb": frozenset({"instruction", "rgb", "proprioception"}),
    "robot_rgbd": frozenset(
        {
            "instruction",
            "rgb",
            "proprioception",
            "depth",
            "intrinsics",
            "extrinsics",
        }
    ),
}
_REQUIRED_FIELDS = frozenset({"rgb", "proprioception"})


def sensor_fields(profile: str, fields: list[str]) -> tuple[str, ...]:
    """Validate requested symbolic sensor fields for ``profile``.

    The profile must be supported, the list must contain unique exact field
    names permitted by that profile, and it must include ``rgb`` and
    ``proprioception``. Returns the requested names in lexical order without
    adding fields.

    Raises:
        ValueError: If the profile, list, or any field is invalid.
    """
    if not isinstance(profile, str) or profile not in _PROFILE_FIELDS:
        raise ValueError("invalid profile")

    if not isinstance(fields, list):
        raise ValueError("fields must be a list")

    if any(not isinstance(field, str) for field in fields):
        raise ValueError("fields must contain only strings")

    requested = frozenset(fields)
    if len(requested) != len(fields):
        raise ValueError("fields must be unique")

    allowed = _PROFILE_FIELDS[profile]
    if not requested <= allowed:
        raise ValueError("unknown field for profile")

    if not _REQUIRED_FIELDS <= requested:
        raise ValueError("required field missing")

    return tuple(sorted(requested))
