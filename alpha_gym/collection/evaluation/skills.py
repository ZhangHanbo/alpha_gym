"""Host-side discovery of repeated public subprograms.

A mining report is private provenance. Only a later, separately frozen
library contains callable templates. No observed argument values are
embedded in that library, even when all demonstrations used the same value.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from ..datasets.verify import quality, verify
from ..harness.registry import registry_id
from ..util import digest, read, rows

_REPORT = "alpha_gym.tamp.skills/v1"
_LIBRARY = "alpha_gym.tamp.skill_library/v1"
_MAX_CALLS = 8


def _batch(value):
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative generation batch")
    return value


def _seal(data):
    return {**data, "sha256": digest(data)}


def _checked(data, schema):
    if data.get("schema") != schema or digest({k: v for k, v in data.items() if k != "sha256"}) != data.get(
        "sha256"
    ):
        raise ValueError("Invalid skill artifact")
    return data


def _template(window, specs, receipts, program, contract):
    """Parameterize a contiguous sibling run. Bind opaque IDs to earlier receipts only."""
    params: dict = {}
    stages = []
    plans: dict[str, int] = {}
    for index, call in enumerate(window):
        spec = specs[call["tool"]]
        if call["version"] != spec["version"]:
            raise ValueError("Tool version changed within the episode")
        fields = {k.rstrip("?"): v for k, v in (item.split(":", 1) for item in spec["inputs"])}
        bindings = {}
        for key, value in sorted(call["arguments"].items()):
            if key not in fields:
                return None
            if fields[key] == "ref":
                if key != "plan_id" or value not in plans:
                    return None
                bindings[key] = {"receipt": plans[value], "field": key}
            else:
                name = f"step_{index}_{key}"
                params[name] = fields[key]
                bindings[key] = {"parameter": name}
        result = receipts[call["call_id"]]["result"]
        if call["tool"] == "plan_motion":
            plans[result["plan_id"]] = index
        stages.append(
            dict(
                tool=call["tool"],
                version=call["version"],
                arguments=bindings,
                requires=spec["requires"],
                verification=spec["verification"],
                max_steps=spec["max_steps"],
                check="success",
            )
        )
    return dict(
        profile=program["profile"],
        registry_digest=program["registry_digest"],
        action_contract=contract,
        parameters=params,
        stages=stages,
        max_steps=sum(s["max_steps"] for s in stages),
        recovery=dict(retries=0, on_failure="stop_and_report_stage"),
    )


def _windows(public):
    """Do not flatten nested calls, skip failed stages or join separate branches."""
    catalog = read(public / "tools.json")
    program = read(public / "program.json")
    specs = {t["name"]: t for t in catalog["tools"]}
    receipts = {r["call_id"]: r for r in rows(public / "receipts.jsonl")}
    siblings: dict = defaultdict(list)
    for call in rows(public / "calls.jsonl"):
        siblings[call["parent_call_id"]].append(call)
    for parent, sequence in siblings.items():
        if parent is not None and receipts[parent]["result"]["status"] in (
            "refused",
            "failed",
            "unsupported",
        ):
            continue
        for start, first in enumerate(sequence):
            end = first["start_step"]
            for stop, call in enumerate(sequence[start : start + _MAX_CALLS], start + 1):
                receipt = receipts[call["call_id"]]
                if (
                    call["start_step"] != end
                    or receipt["result"]["status"] != "success"
                    or call["tool"] in {"native_step", "predict_chunk"}
                ):
                    break
                end = receipt["end_step"]
                window = sequence[start:stop]
                if end == first["start_step"] or len({c["tool"] for c in window}) < 2:
                    continue
                template = _template(window, specs, receipts, program, catalog["contract"])
                if template:
                    yield template, [c["call_id"] for c in window]


def _eligible(evidence):
    """Use each physical layout once and never validate on discovery scenes."""
    discovery = {x["layout"] for x in evidence if x["role"] != "validation"}
    validation: dict[str, dict] = {}
    for item in evidence:
        if item["role"] == "validation" and item["layout"] not in discovery:
            validation.setdefault(item["layout"], item)
    return (
        len(discovery) >= 2
        and len({x["parent"] for x in validation.values()}) >= 3
        and len({x["template"] for x in validation.values()}) >= 2
    )


def mine(episodes, batch: int) -> dict:
    """Discover from pilot/search, qualify on held-out public-only validation.

    Refuse corrupt traces. Validation, repeats and branch trials cannot create
    discovery evidence. Research tests never contribute support.
    """
    _batch(batch)
    groups: dict = defaultdict(dict)
    templates = {}
    inspected = set()
    for path in map(Path, episodes):
        result = verify(path)
        row = read(path / "metadata.json")["row"]
        role = row["role"]
        if result.get("phase") in {"test", "transfer", "stress"}:
            continue
        if role not in {"pilot", "search", "validation"} or result["digest"] in inspected:
            continue
        inspected.add(result["digest"])
        if not (result["qualified"] and result["success"] and quality(path)):
            continue
        if role == "validation" and not (result.get("public_only") and result["phase"] == "validation"):
            continue
        layout = read(path / "audit.json")["fingerprint"]
        if not layout:
            raise ValueError("Missing physical layout fingerprint")
        record = dict(
            role=role,
            episode=result["digest"],
            parent=row["parent_task"],
            template=row["scene_template"],
            layout=layout,
            program=result["program"],
        )
        for body, ids in _windows(path / "public"):
            identity = digest(body)
            templates[identity] = body
            groups[identity].setdefault(record["episode"], dict(record, calls=ids))
    entries = []
    for identity, items in sorted(groups.items()):
        support = [items[key] for key in sorted(items)]
        if len({x["layout"] for x in support if x["role"] != "validation"}) < 2:
            continue
        stage = "validated" if _eligible(support) else "candidate"
        entries.append(dict(id=identity, status=stage, program=templates[identity], evidence=support))
    return _seal(dict(schema=_REPORT, batch=batch, inspected=len(inspected), skills=entries))


def release(snapshot: dict, batch: int) -> dict:
    """Freeze a new batch without copying private validation metadata into its programs."""
    _checked(snapshot, _REPORT)
    if _batch(batch) <= _batch(snapshot["batch"]):
        raise ValueError("New skills are only available in a later batch")
    released = []
    for skill in snapshot["skills"]:
        if skill["status"] != "validated":
            continue
        if digest(skill["program"]) != skill["id"] or not _eligible(skill["evidence"]):
            raise ValueError("Invalid skill evidence")
        released.append(dict(id=skill["id"], status="released", program=deepcopy(skill["program"])))
    return _seal(dict(schema=_LIBRARY, batch=batch, skills=released))


def execute(library, skill_id, *, batch, ctx, parameters):
    """Execute inside a registered parent call. Stop at the first non-success receipt."""
    _checked(library, _LIBRARY)
    if _batch(batch) != library["batch"] or not ctx.stack:
        raise ValueError("Expected an active skill call in the frozen batch")
    skill = next((x for x in library["skills"] if x["id"] == skill_id), None)
    if not skill or skill["status"] != "released":
        raise ValueError("Unknown released skill")
    program = skill["program"]
    if (
        digest(program) != skill_id
        or program["profile"] != ctx.profile
        or registry_id(ctx.specs, ctx.models) != program["registry_digest"]
        or parameters.keys() != program["parameters"].keys()
    ):
        raise ValueError("Skill contract mismatch")
    results: list[dict] = []
    for index, stage in enumerate(program["stages"]):
        args = {
            key: parameters[ref["parameter"]] if "parameter" in ref else results[ref["receipt"]][ref["field"]]
            for key, ref in stage["arguments"].items()
        }
        result = ctx.call(stage["tool"], **args)
        if result["status"] != "success":
            return dict(status=result["status"], stage=index, reason=result.get("reason", "stage_check"))
        results.append(result)
    return dict(status="success", stages=len(results))
