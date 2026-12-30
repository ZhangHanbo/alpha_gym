"""Count public policy choices, nested calls and controller records in a verified local review snapshot.

The report is a trusted inspection artifact. It links paired views by episode
and audits the public learner's actual input/target stream, including histories.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from alpha_gym.data_engine.util import digest, encode, write

from .check_horizon import EXTENSIONS
from .review import Review


def _scope(task):
    if task in EXTENSIONS:
        return "long"
    if task in {x.partition("@")[0] for x in EXTENSIONS}:
        return "control"
    return "ordinary"


def _inspect(ep):
    roles: dict[str, Counter] = defaultdict(Counter)
    roots: dict[int, list] = defaultdict(list)
    statuses: Counter[str] = Counter()
    outcomes: Counter[str] = Counter()
    stats: Counter[str] = Counter()
    repeats = []
    sequence, requests, plans, reasons, sources = [], [], [], [], []
    for call in ep.tool_calls(include_results=True):
        role, tool = call["caller"], call["tool"]
        roles[role][tool] += 1
        if (role == "agent") != (call["parent_call_id"] is None):
            raise ValueError("Invalid root caller")
        if tool == "locate" and call["outcome"]["result"].get("method") == "wrist":
            stats["wrist_layout" if role == "agent" else "wrist_lid"] += 1
        if role != "agent":
            continue
        roots[call["decision_id"]].append(call)
        result = call["outcome"]["result"]
        if "viewpoint" in result:
            stats["requested_scan"] += 1
        post = call["outcome"]["end_step"]
        statuses[result["status"]] += 1
        outcomes[result.get("reason") or result["status"]] += 1
        stats["zero_step_calls"] += post == call["start_step"]
        if tool == "reobserve":
            stats["same_tick_reobserve"] += post == call["start_step"] == result.get("observation_ref")
        sequence.append(tool)
        requests.append(dict(tool=tool, arguments=call["arguments"]))
        if result["status"] != "success" and result.get("reason") != "episode_boundary":
            repeats.append(
                dict(
                    turn=call["decision_id"],
                    tool=tool,
                    call=call["call_id"],
                    start=call["start_step"],
                    end=post,
                    reason=result.get("reason"),
                    recoverable=bool(result.get("recoverable")),
                )
            )
    history: list[dict] = []
    tools = None
    for sample in ep.decisions(history_limit=3):
        model, target = sample["input"], sample["target"]
        if model["history"] != history[-3:]:
            raise ValueError("Model history contains missing or non-causal receipts")
        obs = model["observation"]
        if tools is None:
            tools = {t["name"]: t["category"] for t in model["tools"]}
        if tools != {t["name"]: t["category"] for t in model["tools"]}:
            raise ValueError("Registry changed within an episode")
        stats["decision_frames_with_depth"] += any("depth" in c for c in obs["cameras"].values())
        if ep.profile == "benchmark_rgb" and any(c.keys() != {"rgb"} for c in obs["cameras"].values()):
            raise ValueError("Unexpected sensor in RGB learner input")
        plans.append(target["plan"])
        reasons.append(target["rationale"])
        sources.append(target["source"])
        calls = roots.pop(sample["decision_id"])
        if len(calls) > len(target["calls"]):
            raise ValueError("Issued more calls than predicted")
        stats["unissued_requests"] += len(target["calls"]) - len(calls)
        for request, call in zip(target["calls"], calls):
            if request != {k: call[k] for k in ("tool", "arguments")} or request["tool"] not in tools:
                raise ValueError("Target differs from issued public tool or registry")
            history.append(dict(action=request, receipt=call["outcome"]["result"]))
    if roots or not history or not tools:
        raise ValueError("Unmatched or empty decision stream")
    stats.update(
        decisions=len(plans),
        controls=len(ep),
        segments=ep.segment_count,
        plan_changes=sum(a != b for a, b in zip(plans, plans[1:])),
        plan_variants=len({digest(p) for p in plans}),
        rationale_variants=len(set(reasons)),
    )
    final = history[-1]["receipt"]
    stats["terminal_boundary"] = int(final.get("reason") == "episode_boundary")
    phases = Counter(s["phase"] for s in ep.controller_segments())
    stats["derived_segments"] = sum(s.get("derived", False) for s in ep.controller_segments())
    return dict(
        roles={k: dict(v) for k, v in roles.items()},
        registry=tools,
        phases=dict(phases),
        statuses=dict(statuses),
        outcomes=dict(outcomes),
        stats=dict(stats),
        nonterminal_failures=repeats,
        tool_path=sequence,
        request_hash=digest(requests),
        annotation_sources=dict(Counter(sources)),
        plan_hash=digest(plans[0]),
    )


def _summary(samples):
    def counts(stream):
        counts: Counter = Counter()
        for part in stream:
            counts.update(part)
        return dict(counts)

    actors = {k for r in samples for k in r["roles"]}
    roles = {name: counts(r["roles"].get(name, {}) for r in samples) for name in sorted(actors)}
    registry = {k for r in samples for k in r["registry"]}
    any_calls = {k for seq in roles.values() for k in seq}
    return dict(
        pairs=len(samples),
        totals=counts(r["stats"] for r in samples),
        calls=roles,
        exposed=sorted(registry),
        never_selected=sorted(registry - set(roles["agent"])),
        never_issued=sorted(registry - any_calls),
        available_planning=sorted({k for r in samples for k, v in r["registry"].items() if v == "planning"}),
        teacher_operations=counts(r["teacher_operations"] for r in samples),
        statuses=counts(r["statuses"] for r in samples),
        outcomes=counts(r["outcomes"] for r in samples),
        annotation_sources=counts(r["annotation_sources"] for r in samples),
        distinct_tool_paths=len({tuple(r["tool_path"]) for r in samples}),
        distinct_requests=len({r["request_hash"] for r in samples}),
        distinct_initial_plans=len({r["plan_hash"] for r in samples}),
        episodes_with_nonterminal_failure=sum(bool(r["nonterminal_failures"]) for r in samples),
        episodes_with_plan_change=sum(bool(r["stats"]["plan_changes"]) for r in samples),
    )


def audit(snapshot):
    groups: dict[str, list] = defaultdict(list)
    records = []
    for row in snapshot.index["records"]:
        public, i, teachers, k = snapshot.bindings[row["id"]]
        with public.open(i) as episode:
            result = _inspect(episode)
        target = next(teachers.samples("context", rank=k, workers=len(teachers)))["target"]
        result["teacher_operations"] = dict(Counter(x["tool"] for x in target["calls"]))
        scope = _scope(row["task"])
        record = dict(id=row["id"], profile=row["profile"], task=row["task"], slot=row["slot"], **result)
        groups[f"{scope}/{row['profile']}/{row['task'].partition('/')[0]}"].append(record)
        records.append(record)
    return dict(
        schema="alpha_gym.rua.decision_review/v1",
        snapshot=snapshot.index["snapshot"],
        wheel=snapshot.index["wheel"],
        groups={k: _summary(v) for k, v in groups.items()},
        records=records,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Inspect a separate historical corpus instead")
    args = parser.parse_args()
    review = Review(args.root, 8791, args.reference)
    snapshot = review.current if args.reference is None else review.reference
    data = audit(snapshot)
    write(args.output, dict(**data, sha256=digest(data)))
    print(encode({k: v["pairs"] for k, v in data["groups"].items()}))
