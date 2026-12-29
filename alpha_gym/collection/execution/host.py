"""Simulator ownership, projection before IPC and one serial native dispatcher."""

from __future__ import annotations

import errno
import multiprocessing as mp
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np

from alpha_gym import StepUncertainError, make_env
from alpha_gym.benchmarks.libero_reset import training_scope
from alpha_gym.simulations.runtime import PhysicsClockError

from ..cases import validate
from ..harness.contracts import Program
from ..harness.registry import registry
from ..planning.regression import programs
from ..planning.tamp import normal_choices, plan
from ..privileged.state import sensors, state
from ..recording.space import check_space
from ..recording.trace import SCHEMA, TraceRecorder
from ..util import append, digest, write
from .isolation import synchronous_writes
from .public import worker


def _make_collection_env(case):
    if case.env_id == "robocasa365":
        from alpha_gym.benchmarks.robocasa365.adapter import collection_reset_order

        with collection_reset_order():
            return make_env(case)
    return make_env(case)


@contextmanager
def open_case(case, managed=None):
    if case.env_id != "behavior_1k":
        with _make_collection_env(case) as env, training_scope(env):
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


@contextmanager
def _runtime(case, row, managed, pool, recipe, profile=None):
    from alpha_gym.simulations.runtime import EpisodeRuntime

    from ..tasks.bindings import camera_case

    case = camera_case(case, profile)
    if pool is not None and case.env_id != "behavior_1k" and "@" not in row.get("task_ref", ""):
        with pool.acquire(case, recipe=recipe) as ep:
            yield ep
        return
    with open_case(case, managed) as env:
        if "@" in row.get("task_ref", ""):
            from ..tasks import bind_task

            env = bind_task(env, row, sensor_profile=profile)

        def factory(c):
            from ..tasks import bind_task

            return bind_task(_make_collection_env(c), row, sensor_profile=profile)

        with EpisodeRuntime(env, recipe=recipe, factory=factory) as ep:
            yield ep


def _step_sensors(env, raw, profile, timing):
    """Time lazy rendering separately. Eager cameras are included in backend step time."""
    frames = raw["cameras"]
    missing = [name for name in env.camera_names if not frames.get(name)]
    if missing:
        start = time.monotonic()
        rendered = {name: env.render(name) for name in missing}
        timing["render"].append(time.monotonic() - start)
        raw = {**raw, "cameras": {**frames, **rendered}}
    start = time.monotonic()
    observation = sensors(env, raw, profile)
    timing["projection"].append(time.monotonic() - start)
    return observation


def dispatch(
    episode,
    recorder,
    config,
    obs,
    program,
    *,
    stress=None,
    producer_fn=None,
    control_offset=0,
    max_decisions=None,
):
    env = episode.env
    from ..planning.ordered import PULL_AND_CARRY, candidate, pull_and_carry
    from ..planning.regression import public_goal

    ordered = producer_fn is None and program.calls == PULL_AND_CARRY
    if ordered:
        env_id, profile, models = config["env_id"], config["profile"], config["models"]
        specs = registry(env_id, profile, models, toolset=config["toolset"])
        if program not in candidate(public_goal(obs["instruction"], env_id), profile, specs, models):
            raise ValueError("Ordered program differs from the public contract")
        producer_fn = pull_and_carry
    spawn = mp.get_context("spawn")
    host, child = spawn.Pipe()
    proc = spawn.Process(target=worker, args=(child, config, obs, program, producer_fn))
    proc.start()
    child.close()
    ended = False
    success = False
    term = trunc = False
    calls = {}
    last_status = "uncertain"
    try:
        while True:
            if not host.poll(180):
                raise TimeoutError("Public execution deadline")
            op, *data = host.recv()
            if op == "decision":
                if max_decisions is not None and recorder.decisions >= max_decisions:
                    return dict(status="decision_budget", success=success, terminated=term, truncated=trunc)
                recorder.start_decision(data[0])
            elif op == "decision_end":
                recorder.end_decision()
            elif op == "inference":
                recorder.timing["inference"].append(data[0])
            elif op == "begin":
                call = data[0]
                calls[call["call_id"]] = call
                recorder.begin(call)
            elif op == "end":
                receipt = data[0]
                _validate_mask(env, recorder, calls[receipt["call_id"]], receipt["result"])
                recorder.end(receipt)
                last_status = receipt["result"]["status"]
            elif op == "step" and not ended:
                ref, requested, control = data
                prepared = recorder.command(ref, requested, control=control)
                try:
                    start = time.monotonic()
                    raw, reward, term, trunc, info = episode.step(prepared)
                    recorder.timing["step"].append(time.monotonic() - start)
                    info = {**info, "physics_step": episode.physics_step}
                except StepUncertainError as exc:
                    pending = dict(step=recorder.tick, call_id=ref)
                    if isinstance(exc, PhysicsClockError):
                        pending.update(previous=exc.previous, current=exc.current)
                    write(recorder.private / "uncertain.json", pending)
                    raise
                expected = control_offset + recorder.tick + 1
                if info.get("control_step", expected) != expected:
                    raise RuntimeError("Unexpected control clock")
                obs, calibration = _step_sensors(env, raw, config["profile"], recorder.timing)
                if stress:
                    from .stress import outage

                    obs, calibration = outage(
                        recorder.private, obs, calibration, config["profile"], recorder.tick + 1
                    )
                recorder.observe(obs, calibration, state(env, info), info)
                recorder.confirm(info, reward, term, trunc)
                ended = bool(term or trunc or recorder.tick >= config["horizon"])
                success = bool(info.get("success"))
                host.send(dict(obs=obs, end=ended))
            elif op == "finish":
                status = "step_budget" if ended and not (term or trunc) else data[0]
                if ordered and not ended:
                    status = last_status if last_status != "success" else "uncertain"
                return dict(status=status, success=success, terminated=term, truncated=trunc)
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
    arm=None,
    expected_reset=None,
    lock=None,
    transfer=False,
    stress=None,
    stress_source=None,
    toolset="skills",
    pool=None,
    producer_fn=None,
    producer="agent",
    recipe=None,
):
    started = time.monotonic()
    recorder = None
    case = validate(row)
    test = row["role"] in ("research_test", "test_scene", "test_transfer", "test_task")
    if producer not in ("agent", "human", "policy") or (producer_fn is None and producer != "agent"):
        raise ValueError("Unknown producer")
    if producer_fn is not None and (test or lock or frozen or phase != "diagnostic"):
        raise ValueError("External producers require a separate diagnostic trace")
    if recipe and (test or lock or phase != "diagnostic"):
        raise ValueError("Unregistered variation outside diagnostic training")
    if transfer and (
        lock is None or row["role"] not in ("pilot", "research_test", "test_task", "test_transfer")
    ):
        raise ValueError("Transfer is for independent frozen evaluation only")
    if row["role"] in ("test_task", "test_transfer") and not transfer:
        raise ValueError("Held-out parents require explicit transfer")
    freeze_digest = None
    if lock is not None:
        from ..planning.backtracking import load_frozen

        index = row.get("task_ref") or int(row["id"].split("-")[0])
        if row.get("pair_id"):
            from ..planning.paired import load_pair_lock

            if transfer or models or stress or recipe or toolset != "skills":
                raise ValueError("Paired trials must use the registered conditions")
            locked = load_pair_lock(lock, row, profile, arm)
            expected_reset = locked["resets"][row["id"]]
        else:
            locked = load_frozen(lock, index, profile, transfer=transfer)
        toolset = locked.get("toolset", "skills")
        if (not test and row["role"] not in ("pilot", "production")) or qualification:
            raise ValueError("Collection requires independent cases")
        frozen = locked["program"]
        freeze_digest = digest(locked)
        phase = "transfer" if transfer else ("collection" if not test else "test")
    if phase == "collection" and lock is None:
        raise ValueError("Missing program lock")
    if (test or row["role"] == "production") and lock is None:
        raise ValueError("Research tests require a previously frozen program")
    if stress:
        replay = phase == "diagnostic" and stress_source and expected_reset and frozen and not recipe
        if stress != "sensor-outage" or row["role"] != "pilot" or transfer or (lock is None and not replay):
            raise ValueError("Stress tests require a frozen pilot run")
        phase = "stress"
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    check_space(directory)
    models = models or {}
    metadata = dict(
        schema=SCHEMA,
        row=row,
        profile=profile,
        phase=phase,
        started_ns=time.time_ns(),
        producer=producer,
        toolset=toolset,
    )
    if row.get("pair_id"):
        if phase != "diagnostic" and not frozen:
            raise ValueError("Paired cases require a fixed public program")
        if arm is not None:
            metadata["arm"] = arm
    if stress_source:
        metadata["stress_source"] = stress_source
    write(directory / "metadata.json", metadata)
    before_reset = True
    try:
        if case.env_id == "behavior_1k" and not (
            (qualification and "press" in registry(case.env_id, profile, models, qualification=True))
            or (
                toolset in {"r1pro_toggle", "r1pro_stereo"}
                and row.get("task_ref") == "behavior_1k/turning_on_radio"
                and case.split == "train"
                and managed
                and "press" in registry(case.env_id, profile, models, toolset=toolset)
            )
        ):
            raise ValueError(
                "Radio requires qualified RGB-D with a pinned segment model or a managed R1Pro training run"
            )
        with _runtime(case, row, managed, pool, recipe, profile) as episode:
            raw, info = episode.reset()
            before_reset = False
            info = {**info, "physics_step": episode.physics_step}
            env = episode.env
            reset_seconds = time.monotonic() - started
            if info.get("control_step", 0) != 0 or info.get("success"):
                raise ValueError("Invalid initial observation")
            obs, calibration = sensors(env, raw, profile)
            world = state(env, info)
            from ..tasks import audit_reset

            check = audit_reset(env, obs, world)
            if lock and case.env_id.startswith("libero") and not check.get("cross_edition_checked"):
                raise ValueError("Collection requires both LIBERO archives")
            write(directory / "audit.json", check)
            if lock is not None and check["fingerprint"] in {item["layout"] for item in locked["evidence"]}:
                raise ValueError("Collection overlaps search or validation layout")
            if expected_reset and expected_reset != check["physical_digest"]:
                raise ValueError("Branch reset differs from the root physical state")
            if not check["safe"]:
                raise ValueError("Unverified or protected physical state")
            unstable = bool(check.get("unstable_reset"))
            if unstable and frozen is None:
                # Discovery can move on to a different scene. When the
                # candidate is fixed this same reset must count as a loss.
                raise ValueError("Teacher found no geometric witness")
            from alpha_gym.core.contracts import reset_identity

            recorder = TraceRecorder(
                directory,
                profile,
                env.action_spec,
                synchronous=synchronous_writes(case.env_id),
                block_rgb=row.get("track") == "train" and case.env_id != "dual_franka",
            )
            recorder.timing["reset"].append(reset_seconds)
            write(
                recorder.private / "runtime.json",
                dict(
                    episode=episode.episode_id,
                    horizon=info["horizon"],
                    initial=episode.reset_digest,
                    variation=info.get("variation"),
                    rebuilt=episode.rebuilt,
                    lineage=episode.lineage,
                    sensor_options=env.case.options,
                ),
            )
            if stress:
                # The worker only sees the faulty sensor. Keep the original for offline diagnosis.
                from .stress import outage

                obs, calibration = outage(recorder.private, obs, calibration, profile, 0)
            from alpha_gym.simulations.capabilities import inspect_robot

            hardware = inspect_robot(env, info, obs, profile)
            write(recorder.public / "hardware.json", asdict(hardware))
            write(recorder.private / "reset.json", reset_identity(info))
            recorder.observe(obs, calibration, world, info)
            recorder.boundary()
            specs = registry(case.env_id, profile, models, qualification=qualification, toolset=toolset)
            if producer_fn is not None:
                from ..harness.registry import registry_id

                program = Program("external", (), profile, registry_id(specs, models))
            elif frozen is None:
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
                from ..planning.conditional import decode

                program = decode(frozen)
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
                producer=producer,
                toolset=toolset,
                record_turns=True,
                mobile_spec=env.mobile_control_spec if case.env_id == "behavior_1k" else None,
            )
            if unstable:
                outcome = dict(status="layout_rejected", success=False, terminated=False, truncated=False)
            else:
                outcome = dispatch(
                    episode, recorder, config, obs, program, stress=stress, producer_fn=producer_fn
                )
            recorder.close()
            return recorder.seal(
                dict(
                    **outcome,
                    program=digest(asdict(program)),
                    case=row["id"],
                    phase=phase,
                    profile=profile,
                    reset=check["physical_digest"],
                    qualified=check["safe"]
                    and (not unstable or phase in ("search", "validation"))
                    and not qualification
                    and not stress
                    and not recipe
                    and ("@" not in row.get("task_ref", "") or lock is None or bool(locked.get("approved"))),
                    elapsed_s=time.monotonic() - started,
                    public_only=frozen is not None,
                    freeze_digest=freeze_digest,
                )
            )
    except Exception as exc:
        error = exc
        if recorder is not None:
            try:
                recorder.close()
            except Exception as storage_error:
                error = storage_error
        # A full target is a resumable interruption. Never seal it as a
        # policy failure or let the next seed consume the remaining space.
        if isinstance(error, OSError) and error.errno == errno.ENOSPC:
            raise error
        failure = dict(
            case=row["id"],
            profile=profile,
            phase=phase,
            status="error",
            success=False,
            error_type=type(error).__name__,
            reason=str(error)[:1400],
        )
        if before_reset and case.env_id == "robocasa365":
            failure["before_reset"] = True
            if phase == "collection" and producer == "agent" and toolset == "skills":
                from ..tasks.kitchen_screen import production_exhaustion

                if production_exhaustion(row, profile, failure):
                    failure["status"] = "reset_exhausted"
        if isinstance(error, PhysicsClockError) and recorder is not None:
            from .divergence import artifact_digest

            failure["artifacts"] = artifact_digest(directory)
        write(directory / "failure.json", failure)
        return failure
