"""PDDLStream model and Adaptive/Fast-Downward solver for task T08."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ContinuousToken:
    kind: str
    key: tuple[str, ...]

    def __repr__(self) -> str:
        return f"{self.kind}[{','.join(self.key)}]"


@dataclass(frozen=True)
class TAMPAction:
    name: str
    arguments: tuple[object, ...]


@dataclass(frozen=True)
class TAMPSolution:
    actions: tuple[TAMPAction, ...]
    cost: float
    elapsed_s: float
    algorithm: str
    planner: str


def _package_root() -> Path:
    return Path(__file__).resolve().parent


def _pddlstream_checkout() -> Path:
    configured = os.environ.get("ALPHA_GYM_PDDLSTREAM_ROOT")
    checkout = (
        Path(configured).expanduser()
        if configured
        else Path(__file__).resolve().parents[3] / "third_party/pddlstream"
    )
    if not (checkout / "pddlstream").is_dir():
        raise FileNotFoundError(
            "PDDLStream checkout is missing; initialize the revision recorded in "
            "pddl/pddlstream.lock.json or set ALPHA_GYM_PDDLSTREAM_ROOT"
        )
    translate = checkout / "downward/builds/release/bin/translate"
    if not translate.is_dir():
        raise FileNotFoundError(
            f"Fast Downward release build is missing at {translate}; run downward/build.py"
        )
    downward_adapter = checkout / "pddlstream/algorithms/downward.py"
    if "temp_path = temp_dir" not in downward_adapter.read_text(encoding="utf-8"):
        raise RuntimeError(
            "PDDLStream checkout lacks alpha_gym's caller-temp-dir safety patch; "
            "see pddl/pddlstream_temp_dir.patch"
        )
    return checkout


def solve_t08(
    *,
    feasibility_test: Callable[[str, tuple[object, ...]], bool] | None = None,
    max_time_s: float = 60.0,
    subprocess_timeout_s: float | None = None,
) -> TAMPSolution:
    """Solve T08 with PDDLStream Adaptive and Fast Downward A*/LM-cut.

    PDDLStream and its translator run in a subprocess because upstream mutates
    process-global import state. Physical IK/RRT feasibility is audited by the
    executor after the symbolic plan is returned.
    """
    if feasibility_test is not None:
        raise ValueError(
            "in-process feasibility callbacks are unsupported by the isolated planner; "
            "use T08PhysicalExecutor for IK/RRT verification"
        )
    checkout = _pddlstream_checkout()
    started = time.monotonic()
    command = [
        os.fspath(Path(sys.executable)),
        "-m",
        "alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.pddl_worker",
        "--checkout",
        os.fspath(checkout),
        "--max-time-s",
        str(float(max_time_s)),
    ]
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=(max(30.0, float(max_time_s) + 60.0) if subprocess_timeout_s is None else subprocess_timeout_s),
    )
    if completed.stdout:
        print(completed.stdout, end="")
    if completed.returncode:
        raise RuntimeError(
            f"isolated PDDLStream worker failed ({completed.returncode}): "
            f"{completed.stderr[-2000:]}"
        )
    prefix = "ALPHA_GYM_PDDL_RESULT="
    result_line = next(
        (line for line in reversed(completed.stdout.splitlines()) if line.startswith(prefix)),
        None,
    )
    if result_line is None:
        raise RuntimeError("isolated PDDLStream worker returned no machine-readable result")
    payload = json.loads(result_line.removeprefix(prefix))
    actions = tuple(
        TAMPAction(str(action["name"]), tuple(action["arguments"]))
        for action in payload["actions"]
    )
    return TAMPSolution(
        actions=actions,
        cost=float(payload["cost"]),
        elapsed_s=float(payload.get("elapsed_s", time.monotonic() - started)),
        algorithm=str(payload["algorithm"]),
        planner=str(payload["planner"]),
    )


def schedule_t08(actions: tuple[TAMPAction, ...]) -> tuple[TAMPAction, ...]:
    """Choose the canonical valid topological order for physical execution.

    PDDLStream returns a valid sequential plan, but independent plate, bowl,
    and drawer branches admit many equivalent orderings.  The physical
    executor uses a deterministic partial-order linearization: first remove
    the plate that neighbours the mug, then complete
    the bowl branch, and finally execute the drawer branch while treating both
    filled open containers as obstacles.  This
    preserves every dependency and the eight-action optimal cost.
    """

    indexed: dict[tuple[str, str], TAMPAction] = {}
    for action in actions:
        target = str(action.arguments[1])
        key = (action.name, target)
        if key in indexed:
            raise ValueError(f"duplicate T08 action: {key}")
        indexed[key] = action
    order = (
        ("PICK", "plate_0"),
        ("PLACE", "plate_0"),
        ("PICK", "bowl_0"),
        ("PLACE", "bowl_0"),
        ("OPEN", "drawer"),
        ("PICK", "mug_0"),
        ("PLACE", "mug_0"),
        ("CLOSE", "drawer"),
    )
    missing = [key for key in order if key not in indexed]
    extras = sorted(set(indexed) - set(order))
    if missing or extras:
        raise ValueError(f"unexpected T08 plan actions: missing={missing}, extras={extras}")
    return tuple(indexed[key] for key in order)


__all__ = ["ContinuousToken", "TAMPAction", "TAMPSolution", "schedule_t08", "solve_t08"]
