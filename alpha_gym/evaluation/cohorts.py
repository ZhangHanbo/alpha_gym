"""Public offline cohort plans and lossless projections for native evaluators.

The qualified evaluators own the population, reset checks and scoring. This
adapter adds portable identities and reads their journals after normal return.
"""

from __future__ import annotations

import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Any

from alpha_gym.catalog import COMPOSE, PROTOCOLS, manifest_digest, rows
from alpha_gym.core import iter_cases
from alpha_gym.envs.batch import encode_result
from alpha_gym.envs.rollout import Policy

from . import external

Record = dict[str, Any]


def plan(protocol: str, **filters: str) -> Record:
    """Describe one full reporting cohort without importing a simulator."""
    if protocol == COMPOSE:
        from alpha_gym.benchmarks.franka_dual_pnp_compose.protocol import REPLICAS, population

        if filters.keys() != {"split"} or filters["split"] not in tuple(REPLICAS):
            raise ValueError("Franka composition requires exactly split=dev or split=eval")
        split = filters["split"]
        episodes = (p for p in population() if p.split == split)
        cases = []
        for case, episode in zip(iter_cases(protocol, split=split), episodes, strict=True):
            if (case.task_id, case.instance, case.seed) != (
                f"composition/{episode.task_id}",
                episode.replica_index,
                episode.scene_seed,
            ):
                raise ValueError("Catalog order differs from the frozen Franka population")
            cases.append(dict(case.record(), episode_id=episode.episode_id))
        cohort = filters
        identity = {"manifest_sha256": manifest_digest(protocol)}
    else:
        # Keep the hashed evaluator byte-for-byte intact. Its population
        # constructor also checks native filter names, order and cardinality.
        manifest, _ = external._population(protocol, filters)
        cases = manifest["cases"]
        cohort = manifest["cohort"]
        identity = {"population_sha256": manifest["population_sha256"]}
    for row in cases:
        row["case_id"] = f"{protocol}/{row['split'] or 'default'}/{row['task_id']}/{row['instance']}"
    return {
        "name": PROTOCOLS[protocol],
        "protocol": protocol,
        "split": cohort.get("split"),
        "cohort": cohort,
        "cases": cases,
        **identity,
    }


def _manifest(path: Path, planned: Record, run: Record) -> Record:
    """Reconstruct the frozen identity independently of the submitted run."""
    if not all(isinstance(run.get(k), str) and run[k].strip() for k in ("policy", "policy_version")):
        raise ValueError("Missing native policy identity")
    if planned["protocol"] == COMPOSE:
        from . import qualification

        if sha256(path.read_bytes()).hexdigest() != planned["manifest_sha256"]:
            raise ValueError("Franka qualification manifest differs from the pinned reference")
        reference = qualification.verify(path)
        expected = {
            "schema": 1,
            "protocol_id": COMPOSE,
            "manifest_sha256": planned["manifest_sha256"],
            "split": planned["split"],
            "cases": len(planned["cases"]),
            "attempts_per_case": 1,
            "reference_engine_match": run["engine"] == reference["engine"],
        }
        resets = reference["qualification"]["reset_sha256"]
    else:
        expected, _ = external._verify(path)
        if expected["population_sha256"] != planned["population_sha256"]:
            raise ValueError("External manifest differs from the requested cohort")
        resets = {}
    actual = {k: run.get(k) for k in expected}
    if encode_result(actual) != encode_result(expected):
        raise ValueError("Native run identity differs from the plan")
    return resets


def _check_pair(
    index: int, case: Record, entry: Record, start: Record, result: Record, resets: Record
) -> None:
    if resets:
        identity = {k: case[k] for k in ("episode_id", "env_id", "task_id", "instance", "split", "seed")}
        identity["family"] = entry["family"]
        matches = all(row.get(k) == v for row in (start, result) for k, v in identity.items())
        reset_match = result.get("reset_sha256") == resets[case["episode_id"]]
        if result.get("reference_reset_match") is not reset_match:
            raise ValueError(f"Franka reset receipt differs from qualification at case {index}")
    else:
        record = {k: v for k, v in case.items() if k != "case_id"}
        matches = start.get("index") == result.get("index") == index and start.get("case") == record
    if not matches or any(type(result.get(k)) is not bool for k in ("success", "terminated", "truncated")):
        raise ValueError(f"Native receipt disagrees with planned case {index}")
    steps = result.get("control_steps")
    if type(steps) is not int or steps < 0:
        raise ValueError(f"Invalid native control count at case {index}")
    if "error" in result:
        if result["success"]:
            raise ValueError(f"An errored attempt cannot succeed at case {index}")
        return
    if not steps or not (result["terminated"] or result["truncated"]):
        raise ValueError(f"No native terminal outcome at case {index}")
    if resets:
        if result["program"]["success"] != result["success"]:
            raise ValueError(f"Native program outcome differs at case {index}")
        return
    reset = result["reset"]
    expected = {k: case[k] for k in ("env_id", "task_id", "instance", "protocol_id", "manifest_sha256")}
    if case["protocol_id"] != external.BEHAVIOR:
        expected["seed"] = case["seed"]
    if case["split"] is not None:
        expected["split"] = case["split"]
    expected["horizon"] = result["horizon"]
    if (
        any(reset.get(k) != v for k, v in expected.items())
        or steps > result["horizon"]
        or entry.get("horizon", result["horizon"]) != result["horizon"]
    ):
        raise ValueError(f"Native reset or horizon differs at case {index}")


def _external_summary(planned: Record, entries: Record, receipts: list[Record]) -> Record:
    """Index terminal receipts by catalog metadata, using only the frozen scorer."""
    grouped: dict[str, dict[str, list[Record]]] = defaultdict(lambda: defaultdict(list))
    for case, row in zip(planned["cases"], receipts, strict=True):
        task = case["task_id"]
        entry = entries[task]
        grouped["task"][task].append(row)
        for key in ("suite", "perturbation", "category", "scene"):
            if entry.get(key):
                grouped[key][entry[key]].append(row)
        if entry.get("suite") and entry.get("perturbation"):
            grouped["suite_perturbation"][f"{entry['suite']}/{entry['perturbation']}"].append(row)
        for name in entry.get("task_sets", ()):
            grouped["task_set"][name].append(row)
    return {
        "type": "summary",
        "protocol_id": planned["protocol"],
        "population_sha256": planned["population_sha256"],
        "cohort": planned["cohort"],
        "overall": external._metrics(receipts),
        "groups": {
            axis: {key: external._metrics(subset) for key, subset in values.items()}
            for axis, values in grouped.items()
        },
    }


def _project(path: Path, planned: Record, summary: Record | None = None) -> Record:
    """Require a complete, ordered native ledger before exposing a score."""
    entries = {item["id"]: item for item in rows(planned["protocol"])}
    trials: list[Record] = []
    receipts: list[Record] = []
    with path.open(encoding="utf-8") as stream:

        def read(kind: str) -> Record:
            raw = stream.readline()
            if not raw.endswith("\n"):
                raise ValueError(f"Incomplete native {kind} record")
            row = json.loads(raw)
            if not isinstance(row, dict) or row.get("type") != kind:
                raise ValueError(f"Expected a native {kind} record")
            return row

        header = read("run")
        resets = _manifest(path.with_name("manifest.json"), planned, header)
        for index, case in enumerate(planned["cases"]):
            start, result = read("start"), read("result")
            _check_pair(index, case, entries[case["task_id"]], start, result, resets)
            receipts.append(
                result
                if resets
                else {
                    k: result[k]
                    for k in ("success", "control_steps", "terminated", "truncated", "error")
                    if k in result
                }
            )
            trials.append(
                {
                    "case_id": case["case_id"],
                    "success": result["success"],
                    "completed": "error" not in result,
                    "controls": result["control_steps"],
                    **{k: result[k] for k in ("error_phase", "error") if k in result},
                }
            )
        saved = read("summary")
        if (summary is not None and saved != summary) or stream.readline():
            raise ValueError("Expected the final native summary")
    if resets:
        from . import franka

        expected = franka._summary(receipts, header["reference_engine_match"])
    else:
        expected = _external_summary(planned, entries, receipts)
    if encode_result(saved) != encode_result(expected):
        raise ValueError("Native summary disagrees with the complete journal")
    projected: Record = {"trials": trials, "native_summary": saved}
    if expected.get("comparable", True) and not expected["overall"]["errors"]:
        projected["official_sr"] = saved["overall"]["success_rate"]
    return projected


def verify(protocol: str, *, filters: dict[str, str], output: Path) -> Record:
    """Reconstruct the expected cohort and verify its artifacts without running a policy.

    This checks internal consistency and qualification, not the authorship of
    the artifacts. Preserve the original file digests separately.
    """
    try:
        return _project(output / "results.jsonl", plan(protocol, **filters))
    except (AttributeError, KeyError, OSError, TypeError) as exc:
        raise ValueError(f"Invalid native evaluation artifacts: {exc}") from exc


def evaluate(
    protocol: str,
    *,
    filters: dict[str, str],
    policy: Policy,
    policy_name: str,
    policy_version: str,
    output: Path,
    endpoint_provider: external.EndpointProvider | None = None,
) -> Record:
    """Run an unmodified evaluator, retaining its exact manifest and journal."""
    planned = plan(protocol, **filters)
    if (protocol == external.BEHAVIOR) != (endpoint_provider is not None):
        raise ValueError("Only BEHAVIOR requires an endpoint provider")
    output.mkdir(parents=True, exist_ok=True)
    manifest, journal = output / "manifest.json", output / "results.jsonl"
    if journal.exists():
        raise FileExistsError(journal)
    options: Record = dict(
        policy=policy, policy_name=policy_name, policy_version=policy_version, output=journal
    )
    if protocol == COMPOSE:
        from . import franka, qualification

        qualification.verify()
        with manifest.open("xb") as stream:
            stream.write(qualification.REFERENCE.read_bytes())
        summary = franka.evaluate(split=planned["split"], **options)
    else:
        external.freeze(manifest, protocol, **filters)
        summary = external.evaluate(manifest, endpoint_provider=endpoint_provider, **options)
    return _project(journal, planned, summary)
