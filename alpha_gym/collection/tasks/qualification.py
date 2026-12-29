"""Independent physical qualification. Never grant success for planning alone."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from alpha_gym.simulations.runtime import EpisodeRuntime

from ..cases import validate
from ..privileged.state import sensors, state
from ..util import digest, read, rows, write
from ..verification import check_examples
from .catalog import registered
from .manifest import split_conflicts, validate_manifest
from .pairs import SCHEMA as PAIRS
from .protection import audit_reset
from .scenes import bind_task


def _hold(env, obs):
    if env.case.env_id == "behavior_1k":
        from ..harness.adapters.mobile_r1pro import _hold as radio_hold

        return radio_hold(SimpleNamespace(obs=obs, mobile_spec=env.mobile_control_spec))[1]
    if env.case.env_id == "dual_franka":
        prop = obs["proprioception"]
        return np.r_[prop[:8], 20.0, prop[8:], 20.0]
    action = np.zeros(env.action_spec.shape)
    if env.case.env_id.startswith("libero"):
        action[-1] = -1
    return action


def _reset(run):
    raw, info = run.reset()
    if info.get("control_step") != 0 or "success" not in info:
        raise ValueError("Initial state is terminal or unverified")
    if info["success"] is not False:
        # The stock 2026 evaluator deliberately returns None at reset. For
        # a training radio only, resolve the sole goal from the clock- and
        # case-bound training sensor before applying the usual reset audit.
        if info["success"] is not None or run.env.case.env_id != "behavior_1k":
            raise ValueError("Initial state is terminal or unverified")
        from ..privileged.radio import validate as radio_state

        if radio_state(run.env.case, info)["on"]:
            raise ValueError("Radio is already on at reset")
    obs, _ = sensors(run.env, raw, "benchmark_rgb")
    if (
        not obs["instruction"]
        or not obs["cameras"]
        or any(frame["rgb"].ndim != 3 for frame in obs["cameras"].values())
    ):
        raise ValueError("Missing instruction or policy camera")
    world = state(run.env, info)
    check = audit_reset(run.env, obs, world)
    if check.get("unstable_reset"):
        raise ValueError("Unstable simulation during reset")
    if hasattr(run.env, "paired_drawer"):
        from .paired_scenes import measure_pair

        if not check.get("cross_edition_checked", True):
            raise ValueError("Paired Classic resets require both pinned archives")
        check = measure_pair(run.env, world, check)
    if not check["safe"]:
        raise ValueError("Unverified or protected physical state")
    return obs, check


def _prove_exclusion(row, managed):
    """Reproduce the denied reset without sending a command or observing a reward."""
    from alpha_gym import Case

    from ..execution.host import open_case

    excluded = row["excluded_reset"]
    original = dict(row["case"], seed=excluded["seed"])
    if digest(original) != excluded["case_sha256"]:
        raise ValueError("Different excluded case")
    with open_case(Case.from_record(original), managed) as env:
        raw, info = env.reset()
        obs, _ = sensors(env, raw, "benchmark_rgb")
        check = audit_reset(env, obs, state(env, info))
        if (
            check.get("safe") is not False
            or not check.get("cross_edition_checked")
            or check.get("reason") != excluded["reason"]
            or check.get("fingerprint") != excluded["fingerprint"]
        ):
            raise ValueError("Excluded reset did not reproduce the protected layout")
    return excluded


def _physical(row, managed):
    from ..execution.host import open_case

    case = validate(row)
    proof = _prove_exclusion(row, managed) if "excluded_reset" in row else None
    with open_case(case, managed) as env, EpisodeRuntime(bind_task(env, row)) as run:
        obs, check = _reset(run)
        _, _, term, trunc, info = run.step(_hold(run.env, obs))
        if term or trunc or info.get("success") is not False or info["control_step"] != 1:
            raise ValueError("No-op reached terminal or ambiguous state")
        _, after = _reset(run)
        if check["fingerprint"] != after["fingerprint"]:
            raise ValueError("Reset after no-op changed physical layout")
        if "pair_id" in row and check["physical_digest"] != after["physical_digest"]:
            raise ValueError("Paired reset did not reproduce complete state")
        return dict(
            **check,
            **({"excluded_reset": proof} if proof else {}),
            instruction=obs["instruction"],
            reset_verified=True,
            noop_verified=True,
            exact_state_repeated=check["physical_digest"] == after["physical_digest"],
        )


def _evidence(record, evidence, source):
    """Use sealed physical traces for solved status. No self-reported pass flags."""
    from ..datasets.verify import quality, verify
    from ..verification.teacher import replay_teacher

    if not isinstance(evidence, dict) or set(evidence) - {"teacher", "examples", "episodes"}:
        raise ValueError("Unknown qualification evidence fields")
    task = registered(record["task_ref"])
    if evidence.get("teacher"):
        record["teacher_solved"] = replay_teacher(source, record["physical_digest"], evidence["teacher"])
    if task["origin"] == "generated" and evidence.get("examples"):
        checks = check_examples(task, evidence["examples"])
        record["verifier_tests"] = checks
        record["verifier_evidence_sha256"] = digest(evidence["examples"])
    candidates = []
    for directory in evidence.get("episodes", ()):
        path = Path(directory)
        meta = read(path / "metadata.json")
        if digest(meta["row"]) != digest(source):
            raise ValueError("Physical evidence does not match this case")
        if meta["phase"] != "collection" or meta.get("producer") != "agent":
            continue
        if type(meta.get("started_ns")) is not int or meta["started_ns"] <= 0:
            raise ValueError("Frozen collection must have a start timestamp")
        candidates.append((meta["started_ns"], meta["profile"], path))
    if not candidates:
        return
    if len({clock for clock, _, _ in candidates}) != len(candidates):
        raise ValueError("Ambiguous collection attempt order")
    if len({profile for _, profile, _ in candidates}) != 1:
        raise ValueError("Evaluate RGB and RGB-D in independent qualification runs")
    # A later successful retry cannot establish public success on the first attempt.
    _, record["profile"], path = min(candidates)
    record["collection_attempts"] = len(candidates)
    result = verify(path)
    if result["reset"] != record["physical_digest"]:
        raise ValueError("Physical evidence does not match this reset")
    if not result["steps"] or not result["success"]:
        return
    if task["origin"] == "generated":
        effects = list(rows(path / "private/effects.jsonl"))
        expected = dict(initialization=True, goal=True, constraint=True, process=True)
        if not effects or effects[-1]["native_metrics"]["training_task"] != expected:
            raise ValueError("Missing composite process or constraint evidence")
    if result["public_only"] and result.get("freeze_digest") and result["phase"] == "collection":
        record["public_solved"] = True
        if (
            result["qualified"]
            and record["role"] in ("pilot", "production")
            and record.get("cross_edition_checked", True)
            and quality(path)
        ):
            record["eligible_trace"] = True


def _probe_record(row, managed=None, evidence=None):
    record = {k: row[k] for k in ("id", "task_ref", "role", "parent_task", "scene_template")}
    record.update(
        environment_valid=False,
        teacher_solved=False,
        public_solved=False,
        releasable=False,
        verifier_valid=registered(row["task_ref"])["origin"] == "native",
    )
    try:
        record.update(_physical(row, managed))
        record.update(environment_valid=True, status="valid")
        if evidence and row["id"] in evidence:
            _evidence(record, evidence[row["id"]], row)
    except Exception as exc:
        record.update(
            status="rejected" if isinstance(exc, ValueError) else "error",
            error_type=type(exc).__name__,
            reason=str(exc)[:512],
            releasable=False,
        )
    if "pair_id" in row:
        record.update(pair_id=row["pair_id"], member=row["member"])
    return record


def _run_probe(row, managed, evidence):
    """Retire native rendering resources with the process that created them."""
    from ..execution.isolation import isolated, separate_process

    if separate_process(row["case"]["env_id"]):
        return isolated(_probe_record, row, managed, evidence)
    return _probe_record(row, managed, evidence)


def _checkpointed(row, managed, evidence, folder):
    """A transient lost control reply invalidates that reset. Never replace a policy result."""
    from ..execution.isolation import TRANSIENT

    path = Path(folder) / (row["id"] + ".json")
    identity = digest([row, (evidence or {}).get(row["id"])])
    receipts = []
    if path.exists():
        saved = read(path)
        if saved.pop("sha256") != digest(saved) or saved["case"] != identity:
            raise ValueError("Reset checkpoint does not belong to this cohort")
        receipts = saved["attempts"]
        if receipts and not (evidence and row["id"] in evidence):
            last = receipts[-1]
            if last.get("error_type") not in TRANSIENT:
                return last.copy()
    for _ in range(3):
        record = _run_probe(row, managed, evidence)
        receipts.append(record)
        snapshot = dict(case=identity, attempts=receipts)
        write(path, dict(**snapshot, sha256=digest(snapshot)))
        if record.get("error_type") not in TRANSIENT:
            break
    return record.copy()


def qualify(manifest, *, managed=None, limit=None, evidence=None, history_roots=(), checkpoints=None):
    """Validate every selected reset, without replacing failed cases with easier ones.

    Optional evidence maps a row ID to independently labeled verifier examples and
    sealed episode paths. Missing runtimes and failed validation are explicit rows.
    """
    validate_manifest(manifest)
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("limit must be a positive integer")
    if evidence and (
        not isinstance(evidence, dict) or set(evidence) - {r["id"] for r in manifest["records"]}
    ):
        raise ValueError("Unknown qualification evidence case")
    entries = [
        _run_probe(row, managed, evidence)
        if checkpoints is None
        else _checkpointed(row, managed, evidence, checkpoints)
        for row in manifest["records"][:limit]
    ]
    if manifest["schema"] == PAIRS:
        from .pair_audit import summarize_probes

        return summarize_probes(manifest, entries, history_roots=history_roots)
    conflicts = split_conflicts(entries)
    invalid = {identifier for conflict in conflicts for identifier in conflict["ids"]}
    layouts = defaultdict(set)
    for record in entries:
        if record["id"] in invalid:
            record.update(status="rejected", reason="split_conflict", releasable=False)
        if record["status"] == "valid":
            layouts[(record["task_ref"], record["role"])].add(record["fingerprint"])
    # A generated verifier needs both an independently labeled suite and a
    # replay-confirmed solution on that same task, before use in any search.
    verified_tasks = {
        entry["task_ref"]
        for entry in entries
        if entry["status"] == "valid"
        and entry["teacher_solved"]
        and entry.get("verifier_tests")
        and all(entry["verifier_tests"].values())
    }
    for record in entries:
        if record["status"] == "valid":
            record["verifier_valid"] |= record["task_ref"] in verified_tasks
            record["releasable"] = record["verifier_valid"] and record.get("eligible_trace", False)
    shortfalls = []
    for task in manifest["tasks"]:
        parent = task["parent_task"]
        requirements = {"search": 4, "validation": 16}
        if parent in manifest["holdout"]:
            requirements = {"test_task": 16}
        if parent in manifest["transfer"]:
            requirements = {"test_transfer": 16}
        for role, count in requirements.items():
            actual = len(layouts[(task["id"], role)])
            if actual < count:
                shortfalls.append(dict(task=task["id"], role=role, required=count, valid=actual))
    result = dict(
        schema="alpha_gym.training.qualification/v2",
        manifest_sha256=manifest["sha256"],
        records=entries,
        conflicts=conflicts,
        counts=dict(Counter(x["status"] for x in entries)),
        independent_layouts=len(set().union(*layouts.values())),
        shortfalls=shortfalls,
        untested=len(manifest["records"]) - len(entries),
    )
    result["sha256"] = digest(result)
    return result
