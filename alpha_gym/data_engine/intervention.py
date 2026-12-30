"""Counterfactual trials starting immediately before a recorded decision.

Only a verified training prefix is eligible. Replay and probes run privately.
A trial owns a fresh recorder with a local step-zero observation and never
appends its actions to the parent's history or inherits a release lock.
"""

from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import asdict
from functools import partial
from itertools import islice
from pathlib import Path

import numpy as np

from alpha_gym.core.contracts import reset_identity
from alpha_gym.recording.receipts import applied_action
from alpha_gym.simulations.randomization import SceneRecipe
from alpha_gym.simulations.state import fingerprint

from .cases import validate
from .datasets.turns import aligned
from .datasets.verify import frame_data, require, verify
from .execution.decisions import PublicSession
from .execution.host import _runtime, dispatch
from .harness.contracts import Program
from .harness.registry import registry, registry_id
from .privileged.state import sensors, state
from .recording.depth import load_depth
from .recording.trace import SCHEMA, TraceRecorder
from .tasks import audit_reset
from .util import digest, read, rows, write


class _Continuation(PublicSession):
    """Only prior public action/receipt pairs are inherited. Never pass a trace handle."""

    def __init__(self, ctx, history):
        super().__init__(ctx)
        self._prefix = history

    def history(self):
        return deepcopy(self._prefix)


def _resume(producer_fn, history, summaries, session):
    ctx = session._ctx
    ctx.history.extend(summaries)
    ctx.next_id = len(summaries)
    continuation = _Continuation(ctx, history)
    producer_fn(continuation)
    if continuation.finished:
        session.finish()


def _prefix(public, producer, decision, *, after_failure=False):
    step = None
    history = []
    for turn, executed in aligned(public, producer=producer):
        if turn["decision_id"] == decision:
            step = turn["observation_step"]
            break
        history.extend(executed)
    else:
        if not (
            after_failure
            and history
            and decision == turn["decision_id"] + 1
            and history[-1]["receipt"]["status"] == "failed"
        ):
            raise ValueError("Unknown decision")
        step = turn["end_step"]
    # get_history exposes completed tools in receipt order, including internal
    # calls. A tool at the same control tick can still belong to a future turn.
    calls = {c["call_id"]: c["tool"] for c in rows(public / "calls.jsonl") if c["decision_id"] < decision}
    summaries = [
        dict(
            tool=calls[r["call_id"]],
            status=r["result"]["status"],
            call_id=r["call_id"],
            end_step=r["end_step"],
        )
        for r in rows(public / "receipts.jsonl")
        if r["call_id"] in calls
    ]
    return step, history, summaries


def _history_digest(public, step, history, summaries, depth):
    # Include every earlier image and measurement. Two prefixes that happen
    # to converge at the fork can still have presented different evidence.
    chain = digest([history, summaries])
    for item in islice(rows(public / "observations.jsonl"), step + 1):
        item.pop("time_ns")
        chain = digest([chain, item, depth.get(item["step"])])
    return chain


def _check_sample(episode, info, profile, public, expected, world, depth):
    tick = episode.tick
    current = state(episode.env, info)
    require(
        world["step"] == expected["step"] == tick
        and digest(current) == digest(world["world"])
        and world["physics_step"] == episode.physics_step
        and world["time"] == info.get("sim_time")
        and world["success"] == info.get("success"),
        f"Physical prefix diverged at {tick}",
    )
    obs, calibration = sensors(episode.env, episode.observe(), profile)
    require(
        obs["instruction"] == expected["instruction"]
        and digest(obs["proprioception"]) == digest(expected["proprioception"]),
        f"Public prefix diverged at {tick}",
    )
    with frame_data(public, expected["frame"]) as rgb:
        require(
            set(obs["cameras"]) == set(rgb.files)
            and all(np.array_equal(obs["cameras"][name]["rgb"], rgb[name]) for name in rgb.files),
            f"Camera prefix diverged at {tick}",
        )
    if tick in depth:
        actual = {
            f"{name}/{key}": np.asarray(value)
            for name, data in calibration.items()
            for key, value in data.items()
        }
        streams = {name: entry["shape"] for name, entry in expected["frame"]["cameras"].items()}
        archive = load_depth(public, depth[tick], tick, streams=streams)
        require(fingerprint(actual) == fingerprint(dict(archive)), f"RGB-D prefix diverged at {tick}")
    return obs, calibration, current


def _check_action(episode, action, effect):
    spec = episode.env.action_spec
    prepared = spec.prepare(action["requested"])
    require(
        action["contract"] == spec.contract
        and action["dtype"] == str(prepared.dtype)
        and np.array_equal(prepared, action["action"]),
        "Command contract mismatch",
    )
    _, reward, term, trunc, info = episode.step(prepared)
    actual = dict(
        step=episode.tick - 1,
        reward=reward,
        terminated=term,
        truncated=trunc,
        success=info.get("success"),
        native_metrics=info.get("native_metrics"),
        applied=applied_action(info, spec.contract, spec.frame),
    )
    if "dispatched_action" in info:
        actual["dispatched_action"] = info["dispatched_action"]
    require(not (term or trunc) and digest(actual) == digest(effect), "Control response diverged or terminal")
    return info


def _replay(parent, source, runtime, profile, step):
    private, public = source / "private", source / "public"
    depth = {}
    if profile == "robot_rgbd":
        depth = {item["step"]: item["artifact"] for item in rows(public / "calibration.jsonl")}
        require(step in depth, "Missing RGB-D evidence at fork")
    observations = rows(public / "observations.jsonl")
    worlds = rows(private / "world.jsonl")
    actions = rows(public / "actions.jsonl")
    effects = rows(private / "effects.jsonl")
    _, info = parent.reset()
    reset = reset_identity(info)
    require(
        parent.reset_digest == runtime["initial"]
        and digest(reset) == digest(read(private / "reset.json"))
        and info["horizon"] == runtime["horizon"],
        "Physical reset diverged",
    )
    for tick in range(step + 1):
        if tick:
            info = _check_action(parent, next(actions), next(effects))
        expected, world = next(observations), next(worlds)
        obs, _, current = _check_sample(parent, info, profile, public, expected, world, depth)
        if tick == 0:
            audit = audit_reset(parent.env, obs, current)
            previous = read(source / "audit.json")
            require(
                audit["safe"]
                and previous["safe"]
                and all(audit[k] == previous[k] for k in ("physical_digest", "fingerprint")),
                "Protected or changed scene",
            )
    return reset, audit, info, expected, world, depth


def _recipe(runtime):
    variation = runtime["variation"]
    if not variation:
        return None
    record = variation["recipe"]
    recipe = SceneRecipe(**{k: v for k, v in record.items() if k not in ("schema", "sha256")})
    require(digest(recipe.record()) == digest(record), "Invalid scene recipe")
    return recipe


def intervene(
    source,
    decision,
    output,
    producer_fn,
    *,
    max_steps=None,
    max_decisions=32,
    models=None,
    qualification=False,
    producer="agent",
):
    """Run a trusted spawn-picklable producer in the normal public worker.

    Decision IDs are zero-based. The child receives the same public observation
    and prior tool history as the source immediately before this decision.
    The simulator clock continues while recorded steps start at zero. No
    held-out cases, unreliable restores or recursive branches are accepted.
    """
    if type(decision) is not int or decision < 0 or not callable(producer_fn):
        raise ValueError("Expected a decision index and public producer")
    if producer not in ("agent", "human", "policy"):
        raise ValueError("Unknown producer")
    if (
        type(max_decisions) is not int
        or max_decisions <= 0
        or (max_steps is not None and (type(max_steps) is not int or max_steps <= 0))
    ):
        raise ValueError("Expected positive branch budgets")
    source, output = Path(source).resolve(), Path(output).resolve()
    require(not output.is_relative_to(source), "Output must be outside the sealed source")
    result = verify(source)
    meta = read(source / "metadata.json")
    row, profile = meta["row"], meta["profile"]
    case = validate(row)
    require(
        meta["schema"] == SCHEMA
        and row["role"] in ("pilot", "search", "validation")
        and meta["phase"] in ("pilot", "diagnostic", "collection", "search", "validation")
        and case.env_id != "behavior_1k",
        "Requires a local v2 training episode",
    )
    runtime = read(source / "private/runtime.json")
    require(
        not runtime["lineage"]
        and not (source / "private/uncertain.json").exists()
        and not (source / "failure.json").exists(),
        "Untrusted or nested branch",
    )
    public = source / "public"
    step, history, summaries = _prefix(
        public,
        meta["producer"],
        decision,
        after_failure=bool(
            row.get("pair_id")
            and not result["success"]
            and not result["terminated"]
            and not result["truncated"]
            and result["status"] == "failed"
        ),
    )
    remaining = runtime["horizon"] - step
    require(remaining > 0, "No episode budget left")
    budget = min(max_steps, remaining) if max_steps is not None else remaining
    toolset = meta["toolset"]
    models = models or {}
    specs = registry(case.env_id, profile, models, qualification=qualification, toolset=toolset)
    registry_hash = registry_id(specs, models)
    require(registry_hash == read(public / "program.json")["registry_digest"], "Tool registry changed")
    program = Program("external", (), profile, registry_hash)
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    write(
        output / "metadata.json",
        dict(
            schema=SCHEMA,
            row=row,
            profile=profile,
            phase="branch",
            started_ns=time.time_ns(),
            producer=producer,
            toolset=toolset,
        ),
    )
    try:
        with _runtime(case, row, None, None, _recipe(runtime)) as parent:
            reset, audit, info, expected, world, depth = _replay(parent, source, runtime, profile, step)
            with parent.fork(parent.checkpoint()) as child:
                obs, calibration, current = _check_sample(
                    child, info, profile, public, expected, world, depth
                )
                tools = read(public / "tools.json")
                require(child.env.action_spec.contract == tools["contract"], "Native action contract changed")
                lineage = {
                    **child.lineage,
                    "parent_episode_id": runtime["episode"],
                    "replay_episode_id": parent.episode_id,
                    "parent_digest": result["digest"],
                    "decision": decision,
                    "history_digest": _history_digest(public, step, history, summaries, depth),
                    "observation_digest": fingerprint(obs),
                    "world_digest": digest(current),
                    "remaining_steps": remaining,
                    "max_steps": budget,
                    "max_decisions": max_decisions,
                    "verified": True,
                }
                write(output / "audit.json", audit)
                recorder = TraceRecorder(output, profile, child.env.action_spec)
                try:
                    recorder.timing["reset"].append(time.monotonic() - started)
                    if (public / "hardware.json").exists():
                        write(recorder.public / "hardware.json", read(public / "hardware.json"))
                    write(recorder.private / "reset.json", reset)
                    write(recorder.private / "branch.json", lineage)
                    write(
                        recorder.private / "runtime.json",
                        dict(
                            episode=child.episode_id,
                            horizon=budget,
                            initial=child.reset_digest,
                            variation=runtime["variation"],
                            rebuilt=child.rebuilt,
                            lineage=lineage,
                        ),
                    )
                    write(recorder.public / "tools.json", tools)
                    write(recorder.public / "program.json", asdict(program))
                    recorder.observe(obs, calibration, current, {**info, "physics_step": child.physics_step})
                    recorder.boundary()
                    config = dict(
                        profile=profile,
                        env_id=case.env_id,
                        models=models,
                        horizon=budget,
                        qualification=qualification,
                        producer=producer,
                        toolset=toolset,
                        record_turns=True,
                    )
                    outcome = dispatch(
                        child,
                        recorder,
                        config,
                        obs,
                        program,
                        control_offset=step,
                        max_decisions=max_decisions,
                        producer_fn=partial(_resume, producer_fn, history, summaries),
                    )
                    require(recorder.decisions and recorder.tick <= budget, "No bounded intervention")
                finally:
                    recorder.close()
                return recorder.seal(
                    dict(
                        **outcome,
                        program=digest(asdict(program)),
                        case=row["id"],
                        phase="branch",
                        profile=profile,
                        reset=audit["physical_digest"],
                        qualified=False,
                        elapsed_s=time.monotonic() - started,
                        public_only=True,
                        freeze_digest=None,
                    )
                )
    except Exception as exc:
        write(
            output / "failure.json",
            dict(
                case=row["id"],
                profile=profile,
                phase="branch",
                status="error",
                success=False,
                error_type=type(exc).__name__,
                reason=str(exc)[:1400],
            ),
        )
        raise
