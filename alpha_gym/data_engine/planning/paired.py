"""Host-side search and locks for matched scene experiments."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from ..harness.registry import registry
from ..tasks import validate_pairs
from ..tasks.pairs import check_pairs
from ..util import digest, read
from .backtracking import implementation
from .conditional import BLOCK, DRAWER, candidates
from .regression import programs

LOCK = "alpha_gym.paired.frozen/v1"
SPLITS = ("search", "validation", "production", "test_scene")
TARGETS = dict(
    dual_franka=10,
    libero_classic=6,
    gain_over_fixed=0.10,
    max_loss_vs_skill=0.05,
    minimum_opportunities=16,
    recovery=0.30,
    alignment=1.0,
    leaks=0,
    mislabels=0,
    contamination=0,
)


def public_programs(env, profile, effect):
    if (env, effect) not in {("dual_franka", "placed"), ("libero_classic", "inside")}:
        raise ValueError("Incompatible teacher effect")
    specs = registry(env, profile, toolset="skills")
    options = list(candidates(effect, profile, specs, {}))
    if len(options) != 4:
        raise ValueError("Insufficient verified public tools")
    parent = next(p for p in programs(effect, profile, specs, {}) if p.calls[-1] == "carry")
    return dict(zip(("A", "B0", "B1", "C", "D"), map(asdict, (parent, *options)), strict=True))


def qualified(manifest, qualification):
    validate_pairs(manifest)
    q = qualification
    if (
        q["manifest_sha256"] != manifest["sha256"]
        or q["sha256"] != digest({k: v for k, v in q.items() if k != "sha256"})
        or q["counts"] != {"valid": len(manifest["records"])}
        or q["independent_layouts"] != len(manifest["records"]) // 2
        or q["distinct_physical_states"] != len(manifest["records"])
        or q["untested"]
        or q["conflicts"]
        or q["shortfalls"]
        or check_pairs(q["records"])
        or q["historical_fingerprints_checked"] < 1
        or q["protected_franka_layouts"] < 9420
    ):
        raise ValueError("Incomplete or conflicted physical qualification")
    resets = {}
    for row, test in zip(manifest["records"], q["records"], strict=True):
        franka = row["case"]["env_id"] == "dual_franka"
        if (
            test["frozen_states_checked"] < (9420 if franka else 14500)
            or test["instruction"].lower().rstrip(".") != (BLOCK if franka else DRAWER)
            or any(row[k] != test[k] for k in ("id", "task_ref", "pair_id", "member", "role", "intervention"))
            or not all(
                test[k]
                for k in (
                    "safe",
                    "environment_valid",
                    "reset_verified",
                    "noop_verified",
                    "exact_state_repeated",
                )
            )
            or len(test["verifier_tests"]) != 8
            or not all(test["verifier_tests"].values())
            or (row["case"]["env_id"] == "libero_classic" and not test.get("cross_edition_checked"))
        ):
            raise ValueError("Invalid pairing or failed verifier probe")
        resets[row["id"]] = test["physical_digest"]
    if len(set(resets.values())) != len(resets):
        raise ValueError("Repeated physical state")
    return resets


def load_pair_lock(path, row, profile, arm):
    from ..cases import validate
    from ..tasks import generate_pairs

    validate(row)
    data = read(Path(path))
    check_lock(data, generate_pairs(), row["task_ref"], profile, arm)
    if row["role"] not in ("production", "test_scene") or row["id"] not in data["resets"]:
        raise ValueError("A locked evaluation requires an independent registered reset")
    return data


def check_lock(lock, manifest, ref, profile, arm):
    dev = [r for r in manifest["records"] if r["task_ref"] == ref and r["role"] in SPLITS[:2]]
    independent = {r["id"] for r in manifest["records"] if r["task_ref"] == ref and r["role"] in SPLITS[2:]}
    if (
        arm not in ("A", "B", "C", "D")
        or lock.get("schema") != LOCK
        or lock.get("digest") != digest({k: v for k, v in lock.items() if k != "digest"})
        or lock["task"] != ref
        or not lock["approved"]
        or lock["code"] != implementation(ref)
        or lock["manifest"] != manifest["sha256"]
        or lock["arm"] != arm
        or lock["toolset"] != "skills"
        or lock["targets"] != TARGETS
        or set(lock["resets"]) != independent
        or len(set(lock["resets"].values())) != 64
        or len(independent) != 64
    ):
        raise ValueError("Changed paired lock or schedule")
    effect = lock["effect"]
    options = public_programs(ref.split("/")[0], profile, effect)
    chosen = fixed_winner(lock["ranking"]) if arm == "B" else arm
    evidence = lock["evidence"]
    if (
        digest(lock["program"]) != digest(options[chosen])
        or lock["candidate"] != chosen
        or [r["case"] for r in evidence] != [r["id"] for r in dev]
        or len(evidence) != 40
        or any(not r["receipt"] or not r["qualified"] for r in evidence)
        or len({r["reset"] for r in evidence}) != 40
        or len({r["layout"] for r in evidence}) != 20
        or any(a["layout"] != b["layout"] for a, b in zip(evidence[::2], evidence[1::2], strict=True))
        or set(lock["resets"].values()).intersection(r["reset"] for r in evidence)
        or (
            arm in ("C", "D")
            and not all(any(r["success"] for r in part) for part in (evidence[:8], evidence[8:]))
        )
    ):
        raise ValueError("Invalid paired program or evidence")


def fixed_winner(ranking):
    """Only validation counts. Resolve exact ties by confirmed movement cost then stable name."""
    if set(ranking) != {"B0", "B1"} or any(r["n"] != 32 for r in ranking.values()):
        raise ValueError("Expected complete fixed-route validation")
    return min(ranking, key=lambda k: (-ranking[k]["wins"], ranking[k]["steps"], k))
