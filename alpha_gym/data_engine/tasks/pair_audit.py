"""Independent verifier, split and reset checks for matched training scenes."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path

from ..util import digest, read
from ..verification import check_examples
from .manifest import split_conflicts
from .pairs import COUNTS, FAMILIES, check_pairs, paired_task, validate_pairs


def verifier_examples(task_ref):
    """Short hand-labeled traces of predicate truth, separate from rollout evidence."""
    task = paired_task(task_ref)
    reset = {"native": False, "safe": True}
    if task["verifier"] == "paired_insertion/v1":
        reset.update({"open(drawer)": False, "inside(object,drawer)": False, "intact(object)": True})
        open_only = {**reset, "open(drawer)": True}
        closed_inside = {**reset, "native": True, "inside(object,drawer)": True}
        done = {**closed_inside, "open(drawer)": True}
        reference = [reset, open_only, done]
        alternative = [open_only, done]
        misses = [[reset, open_only], [open_only, closed_inside]]
    else:
        # Native Franka already requires released, stable placement and no collateral motion.
        released = {**reset, "placed(object)": True}
        done = {**released, "native": True}
        reference = [reset, done]
        alternative = [reset, reset, done]
        misses = [[reset, released], [reset, {**reset, "safe": False}, done]]
    return {
        "reference": reference,
        "alternative": alternative,
        "noop": [reset, reset],
        "reset": [reset],
        "near_miss_1": misses[0],
        "near_miss_2": misses[1],
        "transient": [reset, done, reset],
        "penetration": [reset, {**done, "safe": False}],
    }


def verifier_checks(task_ref):
    return check_examples(paired_task(task_ref), verifier_examples(task_ref))


def _geometry(scene):
    # Identity-independent, matching the 0.1 mm Franka planar hash at reset.
    return digest(sorted(tuple(round(v, 4) for v in xyz[:2]) for xyz in scene.initial_positions))


@lru_cache(maxsize=1)
def _protected_franka():
    from alpha_gym.benchmarks.franka_dual_pnp_compose import protocol
    from alpha_gym.benchmarks.franka_dual_pnp_compose.plans import build_episode_plans
    from alpha_gym.benchmarks.franka_dual_pnp_compose.scene import make_composition_scene

    past = build_episode_plans()
    seeds = {p.scene_seed for p in past}
    frozen = protocol.population()
    if len(past) != 12900 or len(seeds) != 8100 or len(frozen) != 1320:
        raise ValueError("Unexpected historical or frozen population")
    seeds.update(p.scene_seed for p in frozen)
    return seeds, {_geometry(make_composition_scene(seed)) for seed in seeds}


def history_fingerprints(roots):
    """Read prior host-side audit files only, never history in the public process."""
    fingerprints: set[str] = set()
    for root in map(Path, roots):
        if not root.is_dir():
            raise ValueError("Missing historical data directory")
        for path in root.rglob("audit.json"):
            audit = read(path)
            fingerprints.update(audit[k] for k in ("fingerprint", "physical_digest") if audit.get(k))
    return fingerprints


def summarize_probes(manifest, records, *, history_roots=()):
    """Join simulator-specific probes to the immutable schedule, including missing cases."""
    from .paired_scenes import paired_blocks

    validate_pairs(manifest)
    records_by_id = {record["id"]: record for record in records}
    if len(records_by_id) != len(records) or records_by_id.keys() - {r["id"] for r in manifest["records"]}:
        raise ValueError("Unexpected or duplicated physical probe")
    protected_seeds, protected_xy = _protected_franka()
    seen = history_fingerprints(history_roots)
    entries = []
    for row in manifest["records"]:
        ref = row["task_ref"]
        identity = {
            k: row[k]
            for k in ("id", "task_ref", "role", "pair_id", "member", "parent_task", "scene_template")
        }
        entry = dict(records_by_id.get(row["id"], dict(identity, status="missing", reason="missing_probe")))
        if any(entry.get(k) != v for k, v in identity.items()):
            raise ValueError("Mismatched probe identity")
        entries.append(entry)
        if entry["status"] != "valid":
            continue
        try:
            if not all(
                entry[k] is True for k in ("safe", "reset_verified", "noop_verified", "exact_state_repeated")
            ):
                raise ValueError("Unverified reset or no-op")
            if entry["instruction"] != paired_task(ref)["instruction"]:
                raise ValueError("Task instruction drift")
            if entry["physical_digest"] in seen or entry["base_layout"] in seen:
                raise ValueError("Previously observed development layout")
            if row["case"]["env_id"] == "dual_franka":
                scene = paired_blocks(row["intervention"])
                if (
                    scene.seed in protected_seeds
                    or _geometry(scene) in protected_xy
                    or entry["base_layout"] in protected_xy
                ):
                    raise ValueError("Protected Franka layout")
                entry.update(scope="franka_history+dev+eval", frozen_states_checked=len(protected_seeds))
            elif not entry.get("cross_edition_checked") or entry["frozen_states_checked"] != 14500:
                raise ValueError("Missing Classic or Pro state audits")
            entry.update(intervention=row["intervention"], verifier_tests=verifier_checks(ref))
        except (KeyError, ValueError) as error:
            entry.update(status="rejected", reason=str(error), environment_valid=False)
    conflicts = split_conflicts(entries) + check_pairs(entries)
    rejected = {key for problem in conflicts for key in problem["ids"]}
    for entry in entries:
        if entry["id"] in rejected and entry["status"] == "valid":
            entry.update(status="rejected", reason="pair_conflict", environment_valid=False)
        if entry["status"] != "valid":
            entry.update(releasable=False, environment_valid=False)
    valid = [entry for entry in entries if entry["status"] == "valid"]
    groups = Counter((entry["task_ref"], entry["role"]) for entry in valid)
    shortfalls = []
    for parent in FAMILIES:
        ref = parent + "@paired"
        for role, count in COUNTS.items():
            paired = groups[ref, role] // 2
            if paired < count:
                shortfalls.append(dict(task=ref, role=role, required=count, valid=paired))
    # Fixture checks are necessary but cannot independently confer qualification.
    proven = {
        row["task_ref"]
        for row in valid
        if row["role"] in ("search", "validation")
        and row.get("teacher_solved")
        and all(row["verifier_tests"].values())
    }
    for entry in valid:
        entry["verifier_valid"] = entry["task_ref"] in proven
        entry["releasable"] = entry["verifier_valid"] and entry.get("eligible_trace", False)
    result = dict(
        schema="alpha_gym.training.qualification/v2",
        manifest_sha256=manifest["sha256"],
        records=entries,
        conflicts=conflicts,
        counts=dict(Counter(x["status"] for x in entries)),
        independent_layouts=len({entry["base_layout"] for entry in valid}),
        distinct_physical_states=len({entry["physical_digest"] for entry in valid}),
        protected_franka_layouts=len(protected_xy),
        historical_fingerprints_checked=len(seen),
        historical_fingerprints_sha256=digest(sorted(seen)),
        shortfalls=shortfalls,
        untested=len(manifest["records"]) - len(records),
    )
    return dict(result, sha256=digest(result))


def _probe_environment(output, environment, workers):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from alpha_gym.simulations.pool.threads import configure_worker

    from ..engine import _publish
    from .qualification import _probe_record

    manifest = validate_pairs(read(output / "cases.json"))
    selected = [row for row in manifest["records"] if row["case"]["env_id"] == environment]
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn"), initializer=configure_worker
    ) as pool:
        for record in pool.map(_probe_record, selected):
            _publish(output / "probes" / (record["id"] + ".json"), record)


def main():
    """Use two interpreters to avoid loading incompatible simulator dependencies together."""
    import argparse
    import subprocess
    import sys

    from ..engine import _publish
    from .pairs import generate_pairs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classic-python", type=Path)
    parser.add_argument("--history", action="append", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--probe", choices=("libero_classic", "dual_franka"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Expect at least one worker")
    if args.probe:
        _probe_environment(args.output, args.probe, args.workers)
        return 0
    if not args.classic_python or not args.history:
        parser.error("Full audit requires --classic-python and at least one --history root")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    (output / "probes").mkdir()
    manifest = generate_pairs()
    _publish(output / "cases.json", manifest)
    for interpreter, family in ((sys.executable, "dual_franka"), (args.classic_python, "libero_classic")):
        subprocess.run(
            [
                str(interpreter),
                "-m",
                "alpha_gym.data_engine.tasks.pair_audit",
                "--output",
                str(output),
                "--probe",
                family,
                "--workers",
                str(args.workers),
            ],
            check=False,  # a crashed simulator must still leave its missing rows in the report
        )
    records = [read(path) for path in (output / "probes").glob("*.json")]
    report = summarize_probes(manifest, records, history_roots=args.history)
    _publish(output / "qualification.json", report)
    print(report["counts"])
    return int(
        bool(report["shortfalls"] or report["conflicts"] or not report["historical_fingerprints_checked"])
    )


if __name__ == "__main__":
    raise SystemExit(main())
