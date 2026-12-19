"""Native RGB substitution through a spawned public interpreter. Never execute the command."""

import multiprocessing as mp

import pytest

from alpha_gym.data_engine.cases import example, validate
from alpha_gym.data_engine.execution.host import open_case
from alpha_gym.data_engine.execution.public import worker
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs
from alpha_gym.data_engine.privileged.state import sensors
from alpha_gym.data_engine.util import digest


def _first_command(public):
    ctx = mp.get_context("spawn")
    host, child = ctx.Pipe()
    config = dict(env_id="dual_franka", profile="benchmark_rgb", models={}, horizon=1000)
    specs = registry(config["env_id"], config["profile"])
    program = next(programs("placed", config["profile"], specs, {}))
    process = ctx.Process(target=worker, args=(child, config, public, program))
    process.start()
    child.close()
    events = []
    try:
        while True:
            assert host.poll(30), "Public worker did not return a decision"
            event = host.recv()
            events.append(event)
            assert event[0] != "error", event
            if event[0] == "step":
                # Simulate the boundary locally. No host-side simulator handle enters the child.
                host.send(dict(obs=public, end=True))
            if event[0] == "finish":
                break
    finally:
        host.close()
        process.join(timeout=3)
        if process.is_alive():
            process.terminate()
            process.join()
    assert process.exitcode == 0 and sum(event[0] == "step" for event in events) == 1
    return digest(events)


@pytest.mark.requires_pybullet
def test_native_rgb_first_decision_is_invariant_to_private_substitution():
    pytest.importorskip("pybullet")
    with open_case(validate(example(0, 0))) as env:
        obs, _ = env.reset()
        frames = {camera: env.render(camera) for camera in env.camera_names}
        traces = []
        for secret in (23, 901):
            raw = dict(obs, private_goal=secret)
            raw["cameras"] = {
                k: dict(v, depth=secret, extrinsics=secret, segmentation=secret) for k, v in frames.items()
            }
            public, calibration = sensors(env, raw, "benchmark_rgb")
            assert all(v["depth"] == secret for v in calibration.values())
            assert set(public) == {"instruction", "cameras", "proprioception"}
            assert all(set(v) == {"rgb"} for v in public["cameras"].values())
            traces.append(_first_command(public))
        assert traces[0] == traces[1]
        assert env._backend._runtime.world.control_step == 0
