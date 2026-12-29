"""Deterministic reserves for native RoboCasa scenes that fail before the first observation.

Try two fresh seeds in the same kitchen before using another eligible training
kitchen. Every program sees the same physical reset. Every lost initialization
still counts in the validation denominator under its own layout and style.
"""

from __future__ import annotations

from functools import lru_cache

from ..cases import frozen_kitchens
from ..util import digest, read

_LIMIT = 4
_EXHAUSTED = "Ran _load_model() 50 times but could not initialize task!"
DEVELOPMENT = "alpha_gym.rua.kitchen_development/v1"


@lru_cache(maxsize=300)
def kitchen_groups(task):
    """Partition the extra training kitchens once for fitting, diagnosis and screening."""
    from .manifest import _kitchens, _record
    from .upstream import admission

    ref = f"robocasa365/{task}"
    if not admission(ref)["training"]:
        raise ValueError("Expected a pretraining task")
    fixed = {_record(ref, i, "train")["case"]["options"]["layout_id"] for i in range(24)}
    layouts: dict[int, list[int]] = {}
    for layout, style in _kitchens(task, False):
        if layout not in fixed:
            layouts.setdefault(layout, []).append(style)
    ordered = tuple(
        (layout, tuple(layouts[layout]))
        for layout in sorted(layouts, key=lambda x: digest([DEVELOPMENT, task, x]))
    )
    boundary = len(ordered) // 4
    if boundary < 1:
        raise ValueError("Insufficient disjoint pretraining kitchens")
    # Keep the existing fitting set unchanged. Set aside the final two
    # unused layouts from the non-fitting quarter for deterministic reserves.
    split = max(1, boundary - 2)
    return ordered[boundary:], ordered[:split], ordered[split:boundary]


def _eligible(row):
    return (
        row.get("track") == "train"
        and row["role"] in ("search", "validation")
        and row["ordinal"] in range(4, 24)
        and row["case"]["env_id"] == "robocasa365"
        and row["case"]["split"] == "pretrain"
        and row.get("pilot_index") is None
        and row.get("task_ref") == f"robocasa365/{row['case']['task_id']}"
    )


def reserve(row, number):
    """Derive a training-only identity outside the manifest and production seed streams."""
    if not _eligible(row) or "kitchen_draw" in row or type(number) is not int or not 1 <= number <= _LIMIT:
        raise ValueError("Invalid kitchen screening reserve")
    stamp = digest(["alpha_gym.kitchen_screen/v3", row["id"], row["case"], number])
    # [2012M, 2013M) is disjoint from the diagnostic and production seeds.
    stripe = 1_000_000 // (20 * _LIMIT)
    start = 2_012_000_000 + ((row["ordinal"] - 4) * _LIMIT + number - 1) * stripe
    seed = start + int(stamp[:12], 16) % stripe
    while seed in frozen_kitchens():
        seed = start + (seed - start + 1) % stripe
    case = dict(row["case"], seed=seed)
    scene = row["scene_template"]
    if number > 2:
        # Pin both alternative layouts without consulting a policy or any
        # outcomes. Never draw from held-out layouts or the production stream.
        options = case["options"]
        _, _, layouts = kitchen_groups(case["task_id"])
        if len(layouts) < number - 2:
            raise ValueError("No unused training layout for kitchen reserve")
        layout, choices = layouts[number - 3]
        styles = [s for s in choices if s != options["style_id"]]
        if not styles:
            raise ValueError("No alternate training style for kitchen reserve")
        style = styles[int(stamp[12:24], 16) % len(styles)]
        case["options"] = dict(options, layout_id=layout, style_id=style)
        scene = f"layout{layout}/style{style}"
    return dict(row, id="v2-" + stamp[:20], case=case, scene_template=scene, kitchen_draw=number)


def _failure(row, profile):
    return dict(
        case=row["id"],
        status="error",
        success=False,
        error_type="RuntimeError",
        phase=row["role"],
        profile=profile,
        reason=_EXHAUSTED,
        before_reset=True,
    )


def production_exhaustion(row, profile, failure):
    """Recognize an exhausted native draw before the first production observation."""
    case = row["case"]
    if (
        row.get("track") != "train"
        or row.get("role") != "production"
        or case.get("env_id") != "robocasa365"
        or case.get("split") != "pretrain"
        or row.get("task_ref") != f"robocasa365/{case['task_id']}"
        or profile not in ("robot_rgbd", "benchmark_rgb")
    ):
        return False
    expected = dict(_failure(row, profile), phase="collection")
    return digest(failure) == digest(expected)


def production_receipt(folder, row, profile):
    """Require the host marker so historical production failures keep their original classification."""
    return _receipt(folder, row, profile, "skills", production=True)


def _receipt(folder, row, profile, toolset, *, production=False):
    """No audit, program or partial trace may be present for an uninitialized scene."""
    if (
        folder.is_symlink()
        or {f.name for f in folder.iterdir()} != {"metadata.json", "failure.json"}
        or any(p.is_symlink() for p in folder.iterdir())
    ):
        raise ValueError("Unexpected evidence in failed kitchen initialization")
    meta, failure = read(folder / "metadata.json"), read(folder / "failure.json")
    expected = _failure(row, profile)
    if production:
        if not production_exhaustion(row, profile, dict(failure, status="error")):
            raise ValueError("Invalid production initialization loss")
        expected.update(status="reset_exhausted", phase="collection")
    if (
        digest(failure) != digest(expected)
        or meta["row"] != row
        or meta["phase"] != expected["phase"]
        or meta["profile"] != profile
        or meta["toolset"] != toolset
        or meta["producer"] != "agent"
    ):
        raise ValueError("Invalid kitchen initialization receipt")
    return dict(
        case=row["id"], seed=row["case"]["seed"], group=row["scene_template"], receipt=digest([meta, failure])
    )


def first_trial(row, root, run, *, profile, toolset, **options):
    """Only branch zero can select a reserve. Never retry a policy failure."""
    losses: list[dict] = []
    current = row
    for number in range(_LIMIT + 1):
        folder = root / "episodes" / current["id"] / "00"
        result = run(current, folder, phase=row["role"], profile=profile, toolset=toolset, **options)
        if not _eligible(row) or result != _failure(current, profile):
            return current, result, losses
        losses.append(_receipt(folder, current, profile, toolset))
        if number < _LIMIT:
            current = reserve(row, number + 1)
    raise ValueError(f"Kitchen initialization exhausted for {row['id']} and {_LIMIT} reserves")


def screened_row(original, trial, *, root=None, profile=None, toolset=None):
    """Rebuild the draw chain for a detached lock or reverify every source receipt on disk."""
    losses = trial.get("reset_losses", [])
    if not isinstance(losses, list) or len(losses) > _LIMIT or ("reset_losses" in trial and not losses):
        raise ValueError("Invalid screening draw chain")
    row = original
    for number, loss in enumerate(losses, start=1):
        if (
            not isinstance(loss, dict)
            or set(loss) != {"case", "seed", "group", "receipt"}
            or loss["case"] != row["id"]
            or loss["seed"] != row["case"]["seed"]
            or loss["group"] != row["scene_template"]
            or not isinstance(loss["receipt"], str)
            or len(loss["receipt"]) != 64
        ):
            raise ValueError("Invalid kitchen screening loss")
        if root is not None and loss != _receipt(root / "episodes" / row["id"] / "00", row, profile, toolset):
            raise ValueError("Changed kitchen screening evidence")
        row = reserve(original, number)
    if row["id"] != trial["case"]:
        raise ValueError("Invalid screening evidence for manifest row")
    return row


def with_losses(evidence, losses):
    return dict(evidence, reset_losses=losses) if losses else evidence


def attempts(trials):
    """Count initialization losses for all branches without inventing physical reset fingerprints."""
    for trial in trials:
        for loss in trial.get("reset_losses", ()):
            yield dict(case=loss["case"], group=loss["group"], reset=None, success=False, qualified=False)
        yield trial
