"""Isolated post-freeze private trajectories. Never import this module in a public policy worker."""

from __future__ import annotations

from contextlib import ExitStack
from functools import partial
from pathlib import Path

import numpy as np

from ..cases import validate
from ..datasets.verify import verify
from ..execution.host import open_case
from ..execution.observations import proprioception
from ..execution.pair_teacher import _verify as verify_witness
from ..planning.backtracking import validate_frozen
from ..privileged.evaluate import _evaluate
from ..recording.records import read_records, write_records
from ..recording.space import check_space
from ..recording.trace import SCHEMA
from ..util import digest, read, rows, write
from .dataset import file_hash

PAIR = "alpha_gym.rua.teacher/v1"


def _authorize(episode):
    """Only a sealed, independent training attempt can authorize a matching private rollout."""
    result = verify(episode)
    meta = read(episode / "metadata.json")
    row = meta["row"]
    case = validate(row)
    audit = read(episode / "audit.json")
    if (
        meta["schema"] != SCHEMA
        or meta["producer"] != "agent"
        or row["role"] != "production"
        or row.get("track") != "train"
        or row.get("pair_id")
        or not result.get("public_only")
        or result["phase"] != "collection"
        or not result["qualified"]
        or case.protocol_id is not None
        or not audit["safe"]
        or (
            case.env_id.startswith("libero")
            and (
                case.instance is not None
                or case.options.get("init_mode") != "seeded"
                or not audit.get("cross_edition_checked")
            )
        )
        or (case.env_id == "robocasa365" and case.split != "pretrain")
        or (case.env_id == "behavior_1k" and case.split != "train")
        or case.env_id not in {"libero_pro", "libero_classic", "robocasa365", "behavior_1k"}
    ):
        raise ValueError("Requires a verified frozen, training-only public attempt")
    lock = validate_frozen(
        read(episode / "private/frozen.json"), row["task_ref"], result["profile"], result["freeze_digest"]
    )
    if lock["toolset"] != meta["toolset"]:
        raise ValueError("Unregistered tool set")
    return row, case, result


def _states(root):
    files = [root / name for name in ("states.ruat", "states.jsonl.gz") if (root / name).exists()]
    if len(files) != 1 or files[0].is_symlink():
        raise ValueError("Expected one private state stream")
    yield from read_records(files[0])


def _checksums(root):
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Indirect private file")
        if path.is_file():
            files[str(path.relative_to(root))] = file_hash(path)
    return files


def _transition_stream(root, index, trial, *, temperature=False):
    """A teacher action may condition on the pre-action state only."""
    sub = root / str(index)
    states = _states(sub)
    initial = next(states, None)
    if not initial or initial["step"] != 0 or digest(initial["world"]) != trial["reset"]:
        raise ValueError("Missing private reset")
    count = 0
    previous = initial
    flow = not temperature or initial["world"].get("water_on") is True
    for action, receipt, current in zip(
        rows(sub / "dispatch.jsonl"), rows(sub / "confirmed.jsonl"), states, strict=True
    ):
        post = current["step"]
        if temperature:
            flow = flow and current["world"].get("water_on") is True
            if (
                receipt.get("flow_preserved") is not flow
                or type(receipt.get("native_success")) is not bool
                or receipt["success"] is not (receipt["native_success"] and flow)
            ):
                raise ValueError("Temperature or flow confirmation mismatch")
        if (
            action["step"] != count
            or post != count + 1
            or receipt["step"] != post
            or receipt["state_digest"] != digest(current["world"])
            or (post < trial["steps"] and (receipt["terminated"] or receipt["truncated"]))
            or (
                post == trial["steps"]
                and any(trial[k] != receipt[k] for k in ("success", "terminated", "truncated"))
            )
        ):
            raise ValueError("Private confirmation journal diverged")
        target = np.asarray(action["action"])
        if target.ndim != 1 or not np.isfinite(target).all():
            raise ValueError("Invalid private action")
        yield dict(
            step=count,
            input=dict(
                world=previous["world"], proprioception=previous["proprioception"], phase=action["phase"]
            ),
            target=target,
        )
        previous = current
        count += 1
    if count != trial["steps"]:
        raise ValueError("Private T+1 clock mismatch")


def _inspect(root, row, result, k):
    witness = verify_witness(root, row, result["reset"], k)
    evaluation = read(root / "evaluation.json")
    for i, trial in enumerate(evaluation["trials"]):
        for _ in _transition_stream(
            root, i, trial, temperature=row.get("task_ref") == "robocasa365/AdjustWaterTemperature"
        ):
            pass
    return dict(
        schema=PAIR,
        episode=result["digest"],
        freeze=result["freeze_digest"],
        reset=result["reset"],
        attempts=k,
        files=_checksums(root),
        witness=witness,
    )


def pair_teacher(episode, destination, *, k=1, managed=None):
    """Run a separate simulator after the public episode is sealed. Never feed a witness back to it."""
    if type(k) is not int or not 1 <= k <= 3:
        raise ValueError("Expected 1–3 independent TAMP trials")
    episode, destination = Path(episode).resolve(), Path(destination).resolve()
    if destination.is_relative_to(episode) or episode.is_relative_to(destination):
        raise ValueError("Private trajectories need a separate destination")
    row, case, result = _authorize(episode)
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    with ExitStack() as stack:
        handles = {}

        def capture(path, tick, obs, world):
            check_space(path)
            if tick == 0:
                handles[path] = stack.enter_context(write_records(path / "states.ruat"))
            state = dict(
                step=tick, world=world, proprioception=proprioception(case.env_id, obs["proprioception"])
            )
            handles[path](state)

        _evaluate(
            case,
            row,
            k,
            destination,
            partial(open_case, managed=managed),
            expected_reset=result["reset"],
            record_state=capture,
        )
    manifest = _inspect(destination / "private/teacher", row, result, k)
    write(destination / "pair.json", dict(**manifest, sha256=digest(manifest)))
    return manifest["witness"]


def verify_pair(episode, destination, *, k=1):
    row, _, result = _authorize(Path(episode))
    destination = Path(destination)
    item = read(destination / "pair.json")
    checksum = item.pop("sha256")
    if digest(item) != checksum or item != _inspect(destination / "private/teacher", row, result, k):
        raise ValueError("Private evidence or pairing has changed")
    return item["witness"]


def private_samples(episode, destination, *, k=1, view="actions"):
    """Explicitly privileged training only. No test, failed or uncertain outcomes."""
    if view not in ("actions", "context"):
        raise ValueError("Unknown private view")
    witness = verify_pair(episode, destination, k=k)
    if not witness["success"]:
        raise ValueError("Teacher did not solve this reset")
    yield from _samples(Path(destination) / "private/teacher", view)


def _samples(root, view):
    """Stream the successful trial after the caller verified the entire pair."""
    trials = read(root / "evaluation.json")["trials"]
    if not trials or not trials[-1]["success"]:
        raise ValueError("No successful private rollout")
    index = len(trials) - 1
    trial = trials[index]
    if view == "actions":
        yield from _transition_stream(root, index, trial)
    else:
        plan = read(root / "plan.json")
        first = next(_states(root / str(index)))
        route = plan["refinement"][index]
        moves = plan["alternatives"][trial["witness"]]["moves"]
        yield dict(
            input=dict(
                world=first["world"],
                proprioception=first["proprioception"],
                goal=plan["goal"],
                problem=plan["symbolic"].get("problem"),
            ),
            target=dict(
                plan=route["operators"],
                calls=[
                    dict(tool=m["operator"], arguments={key: v for key, v in m.items() if key != "operator"})
                    for m in moves
                ],
                rationale="Refine the goal into the ordered controls that reached the verified outcome.",
                source="privileged_tamp",
            ),
        )
