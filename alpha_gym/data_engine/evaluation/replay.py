"""Re-execute recorded native actions locally without invoking a learner or a planner."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from alpha_gym import make_env
from alpha_gym.core.contracts import reset_identity
from alpha_gym.data_engine.cases import validate
from alpha_gym.data_engine.datasets.verify import verify
from alpha_gym.data_engine.execution.observations import CAMERAS, proprioception
from alpha_gym.data_engine.privileged.state import sensors, state
from alpha_gym.data_engine.util import digest, read, rows
from alpha_gym.recording.receipts import applied_action

ATOL = 1e-4


class _Comparison:
    def __init__(self):
        self.first: dict | None = None
        self.maximum = 0.0
        self.first_rgb: dict | None = None
        self.rgb_frames = 0

    def compare_rgb(self, step, env, public, ref, cache, cameras):
        from ..datasets.verify import frame_data

        with frame_data(public, ref, cache=cache) as images:
            for camera in env.camera_names:
                actual = np.asarray((cameras.get(camera) or env.render(camera))["rgb"])
                expected = images[camera]
                self.rgb_frames += 1
                if actual.dtype == expected.dtype and np.array_equal(actual, expected):
                    continue
                if self.first_rgb is None:
                    self.first_rgb = dict(step=step, camera=camera)
                    if self.first is None:
                        self.first = dict(step=step, field=f"rgb.{camera}", error=None)

    def compare(self, step, field, expected, actual):
        if isinstance(expected, dict) and isinstance(actual, dict) and expected.keys() == actual.keys():
            for key, value in expected.items():
                self.compare(step, f"{field}.{key}", value, actual[key])
            return
        error = None
        if isinstance(expected, (list, int, float)) and not isinstance(expected, bool):
            left, right = np.asarray(expected), np.asarray(actual)
            if left.shape == right.shape and left.dtype.kind in "fiu" and right.dtype.kind in "fiu":
                delta = float(np.max(np.abs(left.astype(float) - right), initial=0))
                if np.isfinite(delta):
                    error = delta
                    self.maximum = max(delta, self.maximum)
                    if delta <= ATOL:
                        return
        elif expected == actual and (not isinstance(expected, bool) or isinstance(actual, (bool, np.bool_))):
            return
        if self.first is None:
            self.first = dict(step=step, field=field, error=error)


def _prepare(spec, command):
    if command["contract"] != spec.contract or command["dtype"] != spec.dtype:
        raise ValueError(f"Action contract mismatch at step {command['step']}.")
    values = spec.prepare(command["action"])
    if (spec.low is not None and np.any(values < spec.low)) or (
        spec.high is not None and np.any(values > spec.high)
    ):
        raise ValueError(f"Action out of bounds at step {command['step']}.")
    return values


def _measure(env, observation, worlds, comparison, step):
    name = env.case.env_id
    if name != "robocasa365":
        return proprioception(name, observation["proprioception"])
    # A public mobile observation is relative to the robot. Check global
    # motion separately against the private journal, never a public zero.
    entry = next(worlds, None)
    if entry is None or entry["step"] != step:
        raise ValueError("Private replay clock mismatch.")
    comparison.compare(step, "private_world", digest(entry["world"]), digest(state(env)))
    public, _ = sensors(env, observation, "benchmark_rgb")
    return public["proprioception"]


class _ResetMismatch(ValueError):
    """A verified episode failed to reproduce its initial condition."""


def _replay_context(case, meta, private, *, legacy_viewer):
    """Use the same scene, camera profile, task binding and physics clock as collection."""
    if legacy_viewer:
        return make_env(case), False

    from ..recording.trace import SCHEMA

    if meta.get("schema") != SCHEMA:
        return make_env(case), False

    from ..execution.host import _runtime
    from ..intervention import _recipe

    runtime = private / "runtime.json"
    recipe = _recipe(read(runtime)) if runtime.is_file() else None
    return _runtime(case, meta["row"], None, None, recipe, meta["profile"]), True


def native_steps(episode: Path, result: dict, *, audit_world=False, check_rgb=False, legacy_viewer=False):
    """Yield a borrowed environment and running comparisons for a verified local episode."""
    meta = read(episode / "metadata.json")
    case = validate(meta["row"])
    if case.env_id not in ("dual_franka", "libero_classic", "libero_pro", "robocasa365"):
        raise ValueError("Only local simulation episodes can be replayed.")
    public, private = episode / "public", episode / "private"
    actions = rows(public / "actions.jsonl")
    effects = rows(private / "effects.jsonl")
    comparison = _Comparison()
    frame_cache: dict = {}
    kitchen = case.env_id == "robocasa365"
    context, v2 = _replay_context(case, meta, private, legacy_viewer=legacy_viewer)
    with context as runner:
        if legacy_viewer:
            from alpha_gym.data_engine.tasks import bind_task

            runner = bind_task(runner, meta["row"])
        observation, info = runner.reset()
        env = runner.env if v2 else runner
        if v2:
            info = {**info, "physics_step": runner.physics_step}
        spec = env.action_spec
        if spec.contract != read(public / "tools.json")["contract"]:
            raise ValueError("Simulator does not support the recorded action contract.")
        if set(env.camera_names) != set(CAMERAS[case.env_id]):
            raise ValueError("Simulator cameras differ from the recorded policy cameras.")
        # Older v1 episodes predate reset.json, but all bind the exact initial physics state.
        reset = private / "reset.json"
        if reset.exists() and digest(read(reset)) != digest(reset_identity(info)):
            raise _ResetMismatch("Simulator reset identity differs from the recorded case.")
        if result["reset"] != digest(state(env, info)):
            raise _ResetMismatch("Simulator reset produced a different physical state.")

        worlds = rows(private / "world.jsonl") if audit_world or kitchen else None
        terminated = truncated = False
        for step, expected in enumerate(rows(public / "observations.jsonl")):
            if step:
                # The command at t takes observation t to observation t+1.
                command = next(actions)
                values = _prepare(spec, command)
                observation, reward, terminated, truncated, info = runner.step(values)
                if v2:
                    info = {**info, "physics_step": runner.physics_step}
                actual = dict(
                    step=step - 1,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    success=info.get("success"),
                    native_metrics=info.get("native_metrics"),
                    applied=applied_action(info, spec.contract, spec.frame),
                )
                if v2 and "dispatched_action" in info:
                    actual["dispatched_action"] = info["dispatched_action"]
                comparison.compare(step, "effects", next(effects), actual)
            comparison.compare(step, "control_step", step, info.get("control_step", step))
            if kitchen and audit_world:
                # The full audit compares the global world below, consuming the journal exactly once.
                measured = sensors(env, observation, "benchmark_rgb")[0]["proprioception"]
            else:
                measured = _measure(env, observation, worlds, comparison, step)
            comparison.compare(step, "proprioception", expected["proprioception"], measured)
            comparison.compare(step, "instruction", expected["instruction"], observation["instruction"])

            if check_rgb:
                comparison.compare_rgb(
                    step, env, public, expected["frame"], frame_cache, observation["cameras"]
                )
            if audit_world and worlds is not None:
                # Exact on the same runtime. Do not silently tolerate changes to contacts or object state.
                recorded = next(worlds)
                comparison.compare(step, "world", digest(recorded["world"]), digest(state(env, info)))
                for key, source in (("physics_step", "physics_step"), ("time", "sim_time")):
                    comparison.compare(step, key, recorded[key], info.get(source))
                comparison.compare(step, "success", recorded["success"], info.get("success"))
            yield env, step, comparison, bool(info.get("success"))
            if (terminated or truncated) and step < result["steps"]:
                if audit_world:
                    return  # Effects already identify the mismatch. Never step a terminal simulator.
                raise RuntimeError(f"Native episode ended early at step {step}.")
        if worlds is not None and next(worlds, None) is not None:
            raise ValueError("Extra private replay states.")


def replay_audit(episode, *, check_rgb=False):
    """Return a private, headless reproducibility record. Invalid source seals raise before simulation."""
    episode = Path(episode)
    result = verify(episode)
    if not result["steps"]:
        raise ValueError("Native replay audit requires at least one recorded action")
    summary = dict(
        schema="alpha_gym.tamp.replay-audit/v1",
        case=result["case"],
        episode_digest=result["digest"],
        recorded_steps=result["steps"],
        recorded_success=result["success"],
        numeric_atol=ATOL,
        world_comparison="exact_digest",
        rgb_comparison="exact" if check_rgb else "unchecked",
        reset_metadata=(episode / "private/reset.json").is_file(),
    )
    try:
        for _, step, comparison, success in native_steps(
            episode, result, audit_world=True, check_rgb=check_rgb
        ):
            pass
    except _ResetMismatch as exc:
        return dict(
            summary,
            matched=False,
            replayed_steps=0,
            replayed_success=None,
            max_error=None,
            rgb_frames_checked=0,
            rgb_divergence=None,
            divergence=dict(step=0, field="reset", reason=str(exc)),
        )
    comparison.compare(step, "steps", result["steps"], step)
    comparison.compare(step, "verdict", result["success"], success)
    return dict(
        summary,
        matched=comparison.first is None,
        replayed_steps=step,
        replayed_success=success,
        max_error=comparison.maximum,
        rgb_frames_checked=comparison.rgb_frames,
        rgb_divergence=comparison.first_rgb,
        divergence=comparison.first,
    )
