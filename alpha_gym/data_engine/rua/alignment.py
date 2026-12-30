"""Public event projection and checks shared by the writer and the training reader."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..datasets.turns import aligned
from ..execution.decisions import bind
from ..execution.observations import public_measurements
from ..harness.contracts import PROFILES
from ..recording.segments import STREAM, validate_segments
from ..util import digest, encode, read, rows
from .context import annotate, check_public, matches_annotation
from .schema import check_structure


def _only(row, names):
    return {name: row[name] for name in names}


def project(public: Path, profile: str):
    """Project an already verified v2 trace. Do not copy an input directory or program."""
    if profile not in PROFILES or (public / "calibration.jsonl").exists() != (profile == "robot_rgbd"):
        raise ValueError("Inconsistent sensor profile")
    hw = read(public / "hardware.json")
    tools = read(public / "tools.json")
    observations = list(rows(public / "observations.jsonl"))
    if not observations:
        raise ValueError("Missing initial observation")
    instruction = observations[0]["instruction"]
    props = []
    for i, obs in enumerate(observations):
        if obs["step"] != i or obs["frame"]["index"] != i or obs["instruction"] != instruction:
            raise ValueError("Observation alignment or instruction changed")
        props.append(public_measurements(hw["robot"], obs["proprioception"]))
    actions = list(rows(public / "actions.jsonl"))
    if not actions or any(
        a["step"] != i or a["contract"] != tools["contract"] or a["dtype"] != actions[0]["dtype"]
        for i, a in enumerate(actions)
    ):
        raise ValueError("Native command stream mismatch")
    dtype = np.dtype(actions[0]["dtype"])
    if dtype.kind != "f" or dtype.itemsize not in (4, 8):
        raise ValueError("Invalid native command dtype")
    native = np.asarray([a["action"] for a in actions], dtype=dtype.newbyteorder("<"))
    source_calls = list(rows(public / "calls.jsonl"))
    calls = {
        r["call_id"]: _only(
            r, ("call_id", "decision_id", "tool", "arguments", "caller", "parent_call_id", "start_step")
        )
        for r in source_calls
    }
    if len(calls) != len(source_calls):
        raise ValueError("Duplicate public tool invocation")
    results = {}
    for row in rows(public / "receipts.jsonl"):
        if row["call_id"] in results:
            raise ValueError("Duplicate public tool receipt")
        # Model buffers are a distinct data product. Only the public, structured reply is context.
        result = {k: v for k, v in row["result"].items() if k != "model_io"}
        results[row["call_id"]] = dict(end_step=row["end_step"], result=result)
    turns = []
    previous = None
    for turn, executed in aligned(public):
        label = annotate(instruction, turn["calls"], previous)
        turns.append(dict(step=turn["observation_step"], ids=turn["executed"], target=label))
        previous = dict(action=executed[-1]["action"], receipt=results[turn["executed"][-1]]["result"])
    segments = list(rows(public / STREAM))
    validate_segments(segments, None, calls, results, actions)
    record = dict(
        profile=profile,
        instruction=instruction,
        tools=tools["tools"],
        contract=tools["contract"],
        robot=hw["robot"],
        control_hz=hw.get("control_hz"),
        dimension=hw["dimension"],
        proprioception=props,
        calls=calls,
        receipts=results,
        turns=turns,
        segments=segments,
    )
    validate(record, native)
    return record, native, [obs["frame"] for obs in observations]


def validate(data, actions):
    """No future references, missing controllers or double ownership, even if IDs are reordered."""
    profile = data["profile"]
    if profile not in PROFILES or not isinstance(data["instruction"], str) or not data["instruction"].strip():
        raise ValueError("Missing instruction or observation profile")
    check_public(data, profile)
    check_structure(data)
    for measurement in data["proprioception"]:
        public_measurements(data["robot"], measurement)
    encode(data)
    if (
        not len(actions)
        or actions.shape != (len(data["proprioception"]) - 1, data["dimension"])
        or actions.dtype.kind != "f"
        or not np.isfinite(actions).all()
    ):
        raise ValueError("Invalid actions or T+1 clock")
    specs = {s["name"] for s in data["tools"]}
    calls, ends = data["calls"], data["receipts"]
    if set(calls) != set(ends) or not specs:
        raise ValueError("Unmatched receipts")
    tick = 0
    seen = set()
    previous = None
    for i, turn in enumerate(data["turns"]):
        ids, requests = turn["ids"], turn["target"]["calls"]
        first = data["turns"][0]["target"]
        if (
            tick != turn["step"]
            or not 1 <= len(ids) <= len(requests) <= 32
            or turn["target"].get("source") != first.get("source")
            or turn["target"].get("plan") != first.get("plan")
            or not matches_annotation(turn["target"], data["instruction"], requests, previous)
        ):
            raise ValueError("Invalid decision label or prefix")
        prior: list[tuple[int, dict]] = []
        for j, ref in enumerate(ids):
            call, result = calls[ref], ends[ref]
            request = requests[j]
            if (
                ref in seen
                or call["parent_call_id"] is not None
                or call["caller"] != "agent"
                or call["decision_id"] != i
                or call["start_step"] != tick
                or call["tool"] != request["tool"]
                or digest(call["arguments"]) != digest(bind(request["arguments"], prior, tick))
                or (j and prior[-1][1]["status"] != "success")
            ):
                raise ValueError("Root decision does not match its call")
            seen.add(ref)
            tick = result["end_step"]
            prior.append((tick, result["result"]))
            previous = dict(action=request, receipt=result["result"])
        if len(ids) < len(requests) and prior[-1][1]["status"] == "success":
            raise ValueError("Missing requested call")
    if tick != len(actions):
        raise ValueError("Decision clock gap")
    for ref, item in calls.items():
        if (
            item["call_id"] != ref
            or item["tool"] not in specs
            or not 0 <= item["start_step"] <= ends[ref]["end_step"] <= tick
        ):
            raise ValueError("Invalid tool record")
        current = ref
        path = set()
        while current not in seen:
            if current in path:
                raise ValueError("Cycle in call graph")
            path.add(current)
            parent = calls[current]["parent_call_id"]
            if (
                parent not in calls
                or calls[parent]["decision_id"] != item["decision_id"]
                or calls[parent]["start_step"] > calls[current]["start_step"]
                or ends[parent]["end_step"] < ends[current]["end_step"]
            ):
                raise ValueError("Orphaned tool or time outside its parent")
            current = parent
    # A serial tool cannot run two siblings at once. The boundary may be
    # shared by an arbitrary number of pure observation calls.
    siblings: dict[str, list] = {}
    for ref, item in calls.items():
        if item["parent_call_id"] is not None:
            siblings.setdefault(item["parent_call_id"], []).append(
                (item["start_step"], ends[ref]["end_step"])
            )
    for group in siblings.values():
        ordered = sorted(group)
        if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
            raise ValueError("Concurrent sibling calls in a serial tool trace")
    validate_segments(data["segments"], None, calls, ends, None, steps=tick)
