"""Paired measurement coverage summary for validation arms."""

_FIELDS = frozenset({"scene", "profile", "condition", "arm", "repeat", "outcome"})
_SCENES = (1, 2, 3)
_PROFILES = ("robot_rgbd", "benchmark_rgb")
_CONDITIONS = (
    "clear",
    "withheld",
    "image_reference",
    "tool_value",
    "missing_receipt",
)
_VALID_CONDITIONS = frozenset(("clear", "withheld"))
_ARMS = ("structure", "replay")
_OUTCOMES = ("accept", "reject", "error")
_SEMANTIC_FAULTS = ("image_reference", "tool_value")
_EXPECTED = len(_SCENES) * len(_PROFILES) * len(_CONDITIONS) * len(_ARMS) * 2


def _is_allowed_string(value: object, allowed: tuple[str, ...]) -> bool:
    """Return whether value is an exact string contained in allowed."""
    return type(value) is str and value in allowed


def _validate_rows(
    rows: object,
) -> list[tuple[int, str, str, str, int, str]]:
    """Validate rows exactly and return normalized tuples, or raise ValueError."""
    if type(rows) is not list:
        raise ValueError("rows must be an exact list")

    seen: set[tuple[int, str, str, str, int]] = set()
    normalized: list[tuple[int, str, str, str, int, str]] = []
    for index, row in enumerate(rows):
        if type(row) is not dict:
            raise ValueError(f"row {index} must be an exact dict")
        if set(row) != _FIELDS:
            raise ValueError(f"row {index} must have exact fields")

        scene = row["scene"]
        profile = row["profile"]
        condition = row["condition"]
        arm = row["arm"]
        repeat = row["repeat"]
        outcome = row["outcome"]

        if type(scene) is not int or scene not in _SCENES:
            raise ValueError(f"row {index} has an invalid scene")
        if not _is_allowed_string(profile, _PROFILES):
            raise ValueError(f"row {index} has an invalid profile")
        if not _is_allowed_string(condition, _CONDITIONS):
            raise ValueError(f"row {index} has an invalid condition")
        if not _is_allowed_string(arm, _ARMS):
            raise ValueError(f"row {index} has an invalid arm")
        if type(repeat) is not int or repeat not in (0, 1):
            raise ValueError(f"row {index} has an invalid repeat")
        if not _is_allowed_string(outcome, _OUTCOMES):
            raise ValueError(f"row {index} has an invalid outcome")

        coordinate = (scene, profile, condition, arm, repeat)
        if coordinate in seen:
            raise ValueError(f"row {index} duplicates a measurement")
        seen.add(coordinate)
        normalized.append((scene, profile, condition, arm, repeat, outcome))
    return normalized


def _scene_improved(
    scene: int,
    outcomes: dict[tuple[int, str, str, str, int], str],
) -> bool:
    """Return whether one profile+fault is fixed on both repetitions."""
    for profile in _PROFILES:
        for condition in _SEMANTIC_FAULTS:
            if all(
                outcomes.get((scene, profile, condition, arm, repeat)) == expected
                for arm, expected in (
                    ("structure", "accept"),
                    ("replay", "reject"),
                )
                for repeat in (0, 1)
            ):
                return True
    return False


def summarize(rows: list[dict]) -> dict:
    """Return exact coverage counts for paired validation measurements."""
    normalized = _validate_rows(rows)
    false_rejects = {arm: 0 for arm in _ARMS}
    false_accepts = {arm: 0 for arm in _ARMS}
    control_misses = {arm: 0 for arm in _ARMS}
    errors = 0

    observations: dict[tuple[int, str, str, str], dict[int, str]] = {}
    outcomes: dict[tuple[int, str, str, str, int], str] = {}

    for scene, profile, condition, arm, repeat, outcome in normalized:
        outcomes[(scene, profile, condition, arm, repeat)] = outcome
        group = (scene, profile, condition, arm)
        observations.setdefault(group, {})[repeat] = outcome

        if outcome == "error":
            errors += 1
        if condition in _VALID_CONDITIONS:
            if outcome == "reject":
                false_rejects[arm] += 1
        elif outcome == "accept":
            false_accepts[arm] += 1
        if condition == "missing_receipt" and outcome == "accept":
            control_misses[arm] += 1

    unstable = sum(1 for repeats in observations.values() if len(repeats) == 2 and repeats[0] != repeats[1])
    improved_scenes = sorted(scene for scene in _SCENES if _scene_improved(scene, outcomes))
    missing = _EXPECTED - len(normalized)
    passed = (
        missing == 0
        and errors == 0
        and unstable == 0
        and all(count == 0 for count in false_rejects.values())
        and all(count == 0 for count in control_misses.values())
        and false_accepts["replay"] == 0
        and improved_scenes == [1, 2, 3]
    )

    return {
        "expected": _EXPECTED,
        "observed": len(normalized),
        "missing": missing,
        "errors": errors,
        "unstable": unstable,
        "false_rejects": false_rejects,
        "false_accepts": false_accepts,
        "control_misses": control_misses,
        "improved_scenes": improved_scenes,
        "passed": passed,
    }
