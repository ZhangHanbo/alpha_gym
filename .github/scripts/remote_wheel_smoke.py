"""Run with SDK-only Python -I against an independently launched Franka server."""

import importlib.util
import sys
from importlib.resources import files

import numpy as np

from alpha_gym.remote import Client, Record

assert files("alpha_gym.remote").joinpath("remote_sim.proto").is_file()
assert "alpha_gym.benchmarks" not in sys.modules
for package in ("pybullet", "torch", "isaacsim"):
    assert importlib.util.find_spec(package) is None, package

with Client(sys.argv[1]) as client:
    assert client.descriptor["action"]["dim"] == 14
    client.reset(seed=1)
    action = np.zeros(14)
    action[6] = action[13] = 0.08
    action[2] = 0.002
    spec = client.descriptor["action"]
    result = client.step(action, contract=spec["contract"], frame=spec["frame"])
    assert isinstance(result["result"], Record)
    assert client.control_step == 1
    frame = client.render()
    assert frame.kind == "CameraFrame"
    assert frame.fields["control_step"] == 1
    assert frame.fields["rgb"].std() > 1
    print("PASS remote extra: no simulator packages; Describe, Reset, Step, RGB-D, Close")
