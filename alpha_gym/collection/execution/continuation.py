"""Independent, continuous diagnostic reruns of the old LIBERO skill plus a fixed response.

Never splice or promote a diagnostic rerun to a frozen production sample.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ..datasets.verify import verify
from ..evaluation.recovery import tracking_evidence
from ..planning.conditional import repair
from ..planning.paired import qualified
from ..util import read, write
from .host import attempt


def public_diagnostic(session):
    def call(name, **args):
        return session.act([dict(tool=name, arguments=args)])[0]

    result = call("open", object="top drawer")
    if result["status"] == "success":
        result = call("carry", object="bowl", target="open top drawer")
    if result["status"] == "failed" and result.get("reason") == "tracking_error":
        repair(call, session.observe, "inside", result, "adjust")
    session.finish()


def continuous(root):
    from ..datasets.turns import aligned
    from ..evaluation.counterfactuals import failure_prefix
    from ..evaluation.recovery import failure
    from ..failures import comparison

    manifest = read(root / "manifest.json")
    resets = qualified(manifest, read(root / "qualification/qualification.json"))
    events = []
    for row in manifest["records"]:
        if row["case"]["env_id"] != "libero_classic" or row["role"] not in ("search", "validation"):
            continue
        source = root / "libero_classic" / row["role"] / "A" / row["id"]
        base = verify(source)
        if base["reset"] != resets[row["id"]] or not base["public_only"]:
            raise ValueError("Mismatched initial condition")
        if failure(source / "public") is None:
            continue
        target = root / "continuous" / row["id"]
        if not target.exists():
            attempt(
                row,
                target,
                phase="diagnostic",
                profile="robot_rgbd",
                producer_fn=public_diagnostic,
                expected_reset=base["reset"],
            )
        result = verify(target)
        traces = list(aligned(source / "public"))
        count = len(traces)
        prefix = comparison(source, base)
        reproduced = (
            prefix == comparison(target, result)[:count]
            and list(aligned(target / "public"))[:count] == traces
            and failure_prefix(source, base["steps"]) == failure_prefix(target, base["steps"])
            and result["reset"] == base["reset"]
        )
        response = tracking_evidence(target, result)
        record = dict(
            case=row["id"],
            prefix=reproduced,
            steps=result["steps"],
            success=result["success"],
            recovered=bool(response["recovered"] and reproduced),
            decisions=sorted(response["recovered"]),
            moved=response["moved"],
            resolved=response["resolved"],
        )
        print(record, flush=True)
        events.append(record)
    write(root / "reports/continuous.json", events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    continuous(parser.parse_args().root)
