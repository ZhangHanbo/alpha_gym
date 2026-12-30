"""Reviewed training instructions for inconsistent upstream language.

These alternatives are independent training tasks. They never change an upstream
instruction or goal and never inspect the current scene to select a description.
"""

from __future__ import annotations

from typing import NamedTuple

from ..util import digest

SUFFIX = "@language"
VERIFIER = "aligned_language/v1"

# A training annotation can land within the cross-edition exclusion radius
# despite being sampled independently. Key by the *entire* original Case,
# never by a policy failure, observed success or a partial task description.
# The original reset must reproduce this protection hit at qualification.
_PROTECTED_SEARCH = {
    "66252e4ca67070b7dceefc3d59501718079c9f06dc007a5701cf9e38b7c89588": (
        "f59cf6070ca8c96d637fbb368c2606b8d2898bd9c2431658479fe8ed78a0be35"
    ),
}


def screening_draw(row):
    """One predeclared alternate draw in the gap between v2 and production seeds."""
    if row["track"] != "train" or row["role"] != "search" or not row["task_ref"].endswith(SUFFIX):
        return row
    case = row["case"]
    key = digest(case)
    if key not in _PROTECTED_SEARCH:
        return row
    excluded = dict(
        id=row["id"],
        seed=case["seed"],
        case_sha256=key,
        reason="protected_peer_layout",
        fingerprint=_PROTECTED_SEARCH[key],
    )
    stamp = digest(["alpha_gym.excluded_search/v1", excluded])
    seed = 2_012_000_000 + int(stamp[:12], 16) % 8_000_000
    return dict(row, id="v2-" + stamp[:20], case=dict(case, seed=seed), excluded_reset=excluded)


class Correction(NamedTuple):
    original: str
    instruction: str
    problem_sha256: str


CORRECTIONS = {
    "libero_pro/libero_10_task/8": Correction(
        "put the left moka pot on the stove",
        "put the right moka pot on the stove",
        "d7ee8e57b947a59fc7340b0eaa761457b7d002cd8d37f64408a03a4d46b8a9f6",
    ),
    "libero_pro/libero_10_object/5": Correction(
        "pick up the book and place it in the back compartment of the caddy",
        "pick up the black bowl and place it in the back compartment of the caddy",
        "24b3315362da44beb231096cd1f9b4dfdfc4039c7c043880d922c28af62cfcef",
    ),
    "libero_pro/libero_10_object/6": Correction(
        "put the white mug on the plate and put the chocolate pudding to the right of the plate",
        "put the yellow and white mug on the plate and put the chocolate pudding to the right of the plate",
        "11b09ea7e2102e178dbb3fc72a721f0a1ad2e4efbd244d6d42243e8319315d9e",
    ),
    "libero_pro/libero_10_object/9": Correction(
        "put the yellow and white mug in the microwave and close it",
        "put the red mug in the microwave and close it",
        "b1762c858c707fc4b4c3463bd8f5c599ba1f3c58c6e0151350b8d89c40746822",
    ),
}


def require_consistent(ref):
    if ref in CORRECTIONS:
        raise ValueError(
            f"Upstream instruction conflicts with the signed goal. For training use {ref}{SUFFIX}"
        )


def recipe(base):
    from .upstream import definition

    ref = base["id"]
    change = CORRECTIONS.get(ref)
    if (
        change is None
        or base["origin"] != "native"
        or base["instruction"] != change.original
        or digest(definition(ref)["problem"]) != change.problem_sha256
    ):
        raise ValueError("No reviewed training annotation for this exact instruction and problem")
    return dict(
        base,
        id=ref + SUFFIX,
        origin="generated",
        pilot_index=None,
        instruction=change.instruction,
        verifier=VERIFIER,
        constraints=["aligned", "safe"],
        annotation=dict(upstream=ref, original=change.original, problem_sha256=change.problem_sha256),
    )


def source_ref(ref):
    """Only unwrap registered alternatives. Arbitrary suffixes are never accepted."""
    if ref.endswith(SUFFIX):
        from .catalog import registered

        return registered(ref)["annotation"]["upstream"]
    return ref


def runtime_ref(env):
    return getattr(env, "language_ref", f"{env.case.env_id}/{env.case.task_id}")
