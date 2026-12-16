"""Public-only training reader. The caller mounts just the released directory."""

from __future__ import annotations

from pathlib import Path

from ..util import read, rows


def decisions(public):
    """One target per actual agent invocation. No future frames, returns or private labels."""
    public = Path(public)
    catalog = read(public / "tools.json")
    frames = {r["step"]: r for r in rows(public / "observations.jsonl")}
    depth = {}
    if (public / "calibration.jsonl").exists():
        depth = {r["step"]: r["artifact"] for r in rows(public / "calibration.jsonl")}
    receipts = {r["call_id"]: r for r in rows(public / "receipts.jsonl")}
    history: list = []
    for c in rows(public / "calls.jsonl"):
        if c["caller"] != "agent" or c["parent_call_id"] is not None:
            continue
        step = c["observation_step"]
        observation = dict(frames[step])
        observation.pop("time_ns", None)
        if step in depth:
            observation["depth"] = depth[step]
        target = {k: c[k] for k in ("tool", "version", "arguments")}
        yield dict(observation=observation, tools=catalog, history=history.copy(), target=target)
        history.append(dict(action=target, receipt=receipts[c["call_id"]]["result"]))
