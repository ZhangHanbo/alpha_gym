"""Decision alignment independent of the episode clock. Never infer decisions from subcalls."""

from __future__ import annotations

from ..execution.decisions import bind
from ..util import digest, rows


def aligned(public, *, producer="agent"):
    calls = list(rows(public / "calls.jsonl"))
    receipts = {r["call_id"]: r for r in rows(public / "receipts.jsonl")}
    roots = [c for c in calls if c["parent_call_id"] is None]
    index = tick = 0
    for n, turn in enumerate(rows(public / "decisions.jsonl")):
        if turn["decision_id"] != n or turn["observation_step"] != tick:
            raise ValueError("Decision clock gap")
        ids, requested = turn["executed"], turn["calls"]
        if not ids or len(ids) > len(requested) or len(requested) > 32:
            raise ValueError("Invalid execution prefix")
        prior: list = []
        history = []
        for i, ref in enumerate(ids):
            if index >= len(roots) or (i and prior[-1][1]["status"] != "success"):
                raise ValueError("Continued a failed sequence")
            c = roots[index]
            if (
                c["caller"] != producer
                or c["decision_id"] != n
                or c["call_id"] != ref
                or c["start_step"] != tick
                or c["tool"] != requested[i]["tool"]
                or digest(bind(requested[i]["arguments"], prior, tick)) != digest(c["arguments"])
            ):
                raise ValueError("Decision does not match executed calls")
            receipt = receipts[ref]
            tick = receipt["end_step"]
            prior.append((tick, receipt["result"]))
            history.append(dict(action=requested[i], receipt=receipt["result"]))
            index += 1
        if tick != turn["end_step"] or (len(ids) < len(requested) and prior[-1][1]["status"] == "success"):
            raise ValueError("Truncated successful decision")
        yield turn, history
    if index != len(roots):
        raise ValueError("Unowned roots")
