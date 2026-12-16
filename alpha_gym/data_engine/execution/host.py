"""Simulator ownership, projection before IPC and one serial native dispatcher."""

from __future__ import annotations

import multiprocessing as mp
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np

from alpha_gym import StepUncertainError, make_env

from ..cases import validate
from ..harness.contracts import Program
from ..harness.registry import registry
from ..planning.regression import programs
from ..planning.tamp import normal_choices, plan
from ..privileged.state import audit, sensors, state
from ..recording import Recorder
from ..util import append, digest, write
from .public import worker


@contextmanager
def open_case(case, managed=None):
    if case.env_id != "behavior_1k":
        with make_env(case) as env:
            yield env
        return
    if not managed:
        raise RuntimeError("BEHAVIOR requires a managed worker profile")
    from alpha_gym.catalog.native import BEHAVIOR
    from alpha_gym.dashboard.replay_tunnel import SSHTunnel
    from alpha_gym.remote.managed import ManagedWorkers

    with ManagedWorkers(managed, Path(__file__).resolve().parents[3], tunnel_factory=SSHTunnel) as pool:
        if case.split != "train" or case.task_id != "turning_on_radio":
            raise ValueError("Only training radio episodes can request telemetry")
        pool.profile["behavior"] = {**pool.profile.get("behavior", {}), "training_snapshot": True}
        endpoint = pool.ensure(BEHAVIOR, case.task_id, dict(split=case.split, instance=case.instance))
        with make_env(case.bind(endpoint=endpoint, timeout=120)) as env:
            yield env


def _validate_mask(env, recorder, call, result):
    if "masks" not in result or call["tool"] != "segment" or not env.case.env_id.startswith("libero"):
        return
    from ..privileged.libero import mask

    a = call["arguments"]
    truth = mask(env, a["camera"], a["prompt"])
    scores = [
        float(np.count_nonzero(m & truth) / max(1, np.count_nonzero(m | truth))) for m in result["masks"]
    ]
    append(
        recorder.private / "mask_quality.jsonl",
        dict(call_id=call["call_id"], iou=scores, visible_pixels=int(truth.sum()), step=recorder.tick),
    )


def dispatch(env, recorder, config, obs, program, *, stress=None):
    spawn = mp.get_context("spawn")
    host, child = spawn.Pipe()
    proc = spawn.Process(target=worker, args=(child, config, obs, program))
    proc.start()
    child.close()
    ended = False
    success = False
    term = trunc = False
    calls = {}
    try:
        while True:
            if not host.poll(180):
                raise TimeoutError("Public execution deadline")
            op, *data = host.recv()
            if op == "begin":
                call = data[0]
                calls[call["call_id"]] = call
                recorder.begin(call)
            elif op == "end":
                receipt = data[0]
                _validate_mask(env, recorder, calls[receipt["call_id"]], receipt["result"])
                recorder.end(receipt)
            elif op == "step" and not ended:
                ref, requested = data
                prepared = recorder.command(ref, requested)
                try:
                    raw, reward, term, trunc, info = env.step(prepared)
                except StepUncertainError:
                    write(recorder.private / "uncertain.json", dict(step=recorder.tick, call_id=ref))
                    raise
                if info.get("control_step", recorder.tick + 1) != recorder.tick + 1:
                    raise RuntimeError("Unexpected control clock")
                obs, calibration = sensors(env, raw, config["profile"])
                if stress:
                    from .stress import outage

                    obs, calibration = outage(
                        recorder.private, obs, calibration, config["profile"], recorder.tick + 1
                    )
                recorder.observe(obs, calibration, state(env, info), info)
                recorder.confirm(info, reward, term, trunc)
                ended = bool(term or trunc)
                success = bool(info.get("success"))
                host.send(dict(obs=obs, end=ended))
            elif op == "finish":
                return dict(status=data[0], success=success, terminated=term, truncated=trunc)
            elif op == "error":
                raise RuntimeError(data[0])
            else:
                raise RuntimeError("Unexpected public request")
    finally:
        host.close()
        proc.join(timeout=3)
        if proc.is_alive():
            proc.terminate()
            proc.join()


def attempt(
    row,
    directory,
    *,
    profile="robot_rgbd",
    models=None,
    managed=None,
    variant=0,
    frozen=None,
    qualification=False,
    phase="pilot",
    expected_reset=None,
    lock=None,
    transfer=False,
    stress=None,
):
    case = validate(row)
    if transfer and (lock is None or row["role"] not in ("pilot", "research_test")):
        raise ValueError("Transfer is for independent frozen evaluation only")
    freeze_digest = None
    if lock is not None:
        from ..planning.backtracking import load_frozen

        locked = load_frozen(lock, int(row["id"].split("-")[0]), profile, transfer=transfer)
        if row["role"] not in ("pilot", "production", "research_test") or qualification:
            raise ValueError("Collection requires independent cases")
        frozen = locked["program"]
        freeze_digest = digest(locked)
        phase = "transfer" if transfer else ("collection" if row["role"] != "research_test" else "test")
    if phase == "collection" and lock is None:
        raise ValueError("Missing program lock")
    if row["role"] in ("research_test", "production") and lock is None:
        raise ValueError("Research tests require a previously frozen program")
    if stress:
        if stress != "sensor-outage" or row["role"] != "pilot" or transfer or lock is None:
            raise ValueError("Stress tests require a frozen pilot run")
        phase = "stress"
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    models = models or {}
    metadata = dict(schema="alpha_gym.tamp/v1", row=row, profile=profile, phase=phase)
    write(directory / "metadata.json", metadata)
    try:
        if case.env_id == "behavior_1k" and not (
            qualification and "press" in registry(case.env_id, profile, models, qualification=True)
        ):
            raise ValueError(
                "Radio requires --diagnostic --qualification --profile robot_rgbd and a pinned segment model"
            )
        with open_case(case, managed) as env:
            raw, info = env.reset()
            if info.get("control_step", 0) != 0 or info.get("success"):
                raise ValueError("Invalid initial observation")
            obs, calibration = sensors(env, raw, profile)
            world = state(env, info)
            check = audit(env, obs, world)
            write(directory / "audit.json", check)
            if lock is not None and check["fingerprint"] in {item["layout"] for item in locked["evidence"]}:
                raise ValueError("Collection overlaps search or validation layout")
            if expected_reset and expected_reset != check["physical_digest"]:
                raise ValueError("Branch reset differs from the root physical state")
            if not check["safe"]:
                raise ValueError("Unverified or protected physical state")
            from alpha_gym.core.contracts import reset_identity

            recorder = Recorder(directory, profile, env.action_spec)
            if stress:
                # The worker only sees the faulty sensor. Keep the original for offline diagnosis.
                from .stress import outage

                obs, calibration = outage(recorder.private, obs, calibration, profile, 0)
            write(recorder.private / "reset.json", reset_identity(info))
            recorder.observe(obs, calibration, world, info)
            recorder.boundary()
            specs = registry(case.env_id, profile, models, qualification=qualification)
            if frozen is None:
                teacher = plan(env, obs, world)
                write(recorder.private / "privileged_plan.json", teacher)
                if qualification and case.env_id == "behavior_1k":
                    choices = list(programs(teacher["goal"], profile, specs, models))
                elif teacher["alternatives"]:
                    choices = list(normal_choices(teacher, profile, specs, models))
                else:
                    raise ValueError("Teacher found no geometric witness")
                if not choices or not 0 <= variant < len(choices):
                    raise ValueError("No matching normal program under this observation contract")
                program = choices[variant]
            else:
                program = Program(**{**frozen, "calls": tuple(frozen["calls"])})
            write(recorder.public / "program.json", asdict(program))
            write(
                recorder.public / "tools.json",
                dict(
                    tools=[asdict(v) for v in specs.values()],
                    providers={k: m["sha256"] for k, m in models.items()},
                    contract=env.action_spec.contract,
                ),
            )
            if lock is not None:
                write(recorder.private / "frozen.json", locked)
            config = dict(
                profile=profile,
                env_id=case.env_id,
                models=models,
                horizon=info["horizon"],
                qualification=qualification,
                mobile_spec=env.mobile_control_spec if case.env_id == "behavior_1k" else None,
            )
            outcome = dispatch(env, recorder, config, obs, program, stress=stress)
            return recorder.seal(
                dict(
                    **outcome,
                    program=digest(asdict(program)),
                    case=row["id"],
                    phase=phase,
                    profile=profile,
                    reset=check["physical_digest"],
                    qualified=check["safe"] and not qualification and not stress,
                    public_only=frozen is not None,
                    freeze_digest=freeze_digest,
                )
            )
    except Exception as exc:
        failure = dict(
            case=row["id"],
            profile=profile,
            phase=phase,
            status="error",
            success=False,
            error_type=type(exc).__name__,
            reason=str(exc)[:1400],
        )
        write(directory / "failure.json", failure)
        return failure
