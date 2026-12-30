"""Replay a verified TAMP trace in its native interpreter. No tool or model invocations."""

from __future__ import annotations

import sys
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from alpha_gym import make_env
from alpha_gym.core.contracts import reset_identity
from alpha_gym.dashboard.viewer import Viewer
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
        elif expected == actual:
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


def replay(episode: Path, expected_digest: str):
    result = verify(episode)
    if result["digest"] != expected_digest:
        raise ValueError("Episode changed before replay.")
    case = validate(read(episode / "metadata.json")["row"])
    if case.env_id not in ("dual_franka", "libero_classic", "libero_pro", "robocasa365"):
        raise ValueError("Only local simulation episodes can be replayed.")
    public, private = episode / "public", episode / "private"
    actions = rows(public / "actions.jsonl")
    effects = rows(private / "effects.jsonl")
    worlds = rows(private / "world.jsonl") if case.env_id == "robocasa365" else None
    comparison = _Comparison()
    with make_env(case) as env:
        from alpha_gym.data_engine.tasks import bind_task

        env = bind_task(env, read(episode / "metadata.json")["row"])
        observation, info = env.reset()
        spec = env.action_spec
        if spec.contract != read(public / "tools.json")["contract"]:
            raise ValueError("Simulator does not support the recorded action contract.")
        if set(env.camera_names) != set(CAMERAS[case.env_id]):
            raise ValueError("Simulator cameras differ from the recorded policy cameras.")
        # Older v1 episodes predate reset.json, but all bind the exact initial physics state.
        reset = private / "reset.json"
        if reset.exists() and digest(read(reset)) != digest(reset_identity(info)):
            raise ValueError("Simulator reset identity differs from the recorded case.")
        if result["reset"] != digest(state(env, info)):
            raise ValueError("Simulator reset produced a different physical state.")

        viewer = Viewer(env, enabled=False)
        for step, expected in enumerate(rows(public / "observations.jsonl")):
            if step:
                # The command at t takes observation t to observation t+1.
                command = next(actions)
                values = _prepare(spec, command)
                observation, reward, terminated, truncated, info = env.step(values)
                viewer.invalidate()
                actual = dict(
                    step=step - 1,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    success=info.get("success"),
                    native_metrics=info.get("native_metrics"),
                    applied=applied_action(info, spec.contract, spec.frame),
                )
                comparison.compare(step, "effects", next(effects), actual)
            comparison.compare(step, "control_step", step, info.get("control_step", step))
            measured = _measure(env, observation, worlds, comparison, step)
            comparison.compare(step, "proprioception", expected["proprioception"], measured)
            comparison.compare(step, "instruction", expected["instruction"], observation["instruction"])
            images = {camera: viewer.render(step, camera=camera) for camera in env.camera_names}
            yield dict(step=step, images=images, divergence=comparison.first, maxError=comparison.maximum)
            if step and (terminated or truncated) and step < result["steps"]:
                raise RuntimeError(f"Native episode ended early at step {step}.")
        if worlds is not None and next(worlds, None) is not None:
            raise ValueError("Extra private replay states.")


def main():
    with Connection(int(sys.argv[1])) as pipe:
        try:
            episode, expected = pipe.recv()
            for update in replay(Path(episode), expected):
                pipe.send(update)
                if pipe.recv() != "next":
                    return
            pipe.send(None)
        except Exception as exc:
            pipe.send(dict(error=str(exc) or type(exc).__name__))


if __name__ == "__main__":
    main()
