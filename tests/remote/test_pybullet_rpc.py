import dataclasses
import json
import os
import time

import numpy as np
import pytest

grpc = pytest.importorskip("grpc")

from alpha_gym.benchmarks import get
from alpha_gym.remote import Client, RemoteError, connect
from alpha_gym.remote import remote_sim_pb2 as pb
from alpha_gym.remote.client import PROTOCOL_MAJOR
from alpha_gym.remote.codec import decode, encode_tensor
from alpha_gym.remote.mapping import from_wire
from alpha_gym.remote.pybullet_server import FLEXIV, FRANKA, PyBulletProvider
from alpha_gym.simulations.embodiments import get as get_embodiment
from alpha_gym.simulations.pybullet.action import hold_action
from alpha_gym.simulations.pybullet.flexiv_umi_action import hold_umi_action
from alpha_gym.simulations.runtime_registry import get_runtime_factory
from alpha_gym.simulations.runtime_v2 import ActionCommand, RuntimeV2SimBackendAdapter, SimRuntimeV2


def equal(actual, expected):
    if dataclasses.is_dataclass(actual):
        assert type(actual) is type(expected)
        for field in dataclasses.fields(actual):
            equal(getattr(actual, field.name), getattr(expected, field.name))
    elif isinstance(actual, np.ndarray):
        assert actual.dtype == expected.dtype
        # Same engine/build/host and action trace: no transport tolerance needed.
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            equal(actual[key], expected[key])
    elif isinstance(actual, (tuple, list)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            equal(a, b)
    else:
        assert actual == expected


def action(task, index=0):
    command = hold_action() if task == FRANKA else hold_umi_action()
    values = command.values.copy()
    values[2] = 0.001 if index % 4 < 2 else -0.001
    values[9 if task == FRANKA else 12] = -values[2]
    return ActionCommand(values, command.contract, command.frame)


@pytest.mark.parametrize("task", [FRANKA, FLEXIV])
def test_real_tcp_matches_local_all_states_rgbd_and_seeds(server_factory, task):
    with server_factory(task, horizon=20) as (ready, process, _):
        assert ready["pid"] == process.pid != os.getpid()
        local = PyBulletProvider(task, horizon=20)
        try:
            with connect(ready["endpoint"]) as remote:
                assert isinstance(remote, SimRuntimeV2)
                for seed in (0, 1, 1000):
                    actual = remote.reset(seed=seed)
                    expected = from_wire(local.reset(seed)["observation"])
                    equal(actual, expected)
                    for i in range(20):
                        command = action(task, i)
                        result = remote.step(command)
                        equal(
                            result,
                            from_wire(
                                local.step(
                                    command.values,
                                    command.contract,
                                    command.frame,
                                )["result"]
                            ),
                        )
                        assert result.truncated == (i == 19)
                        for name in remote.robot_names:
                            equal(remote.robot_state(name), local.runtime.robot_state(name))
                        for name in remote.entity_names:
                            equal(remote.entity_state(name), local.runtime.entity_state(name))
                        equal(remote.contacts(), local.runtime.contacts())
                    before = (remote.client.control_step, remote.client.physics_step)
                    time.sleep(0.1)
                    image = remote.render()
                    equal(image, local.runtime.render("base_0_rgb"))
                    assert (image.control_step, image.physics_step) == before
                    assert image.depth_m is not None and np.isfinite(image.depth_m).all()
                    assert image.rgb.std() > 1
                    with pytest.raises(RemoteError, match="EPISODE_FINISHED"):
                        remote.step(command)
        finally:
            local.close()
        assert process.wait(timeout=10) == 0


def test_duplicate_step_old_episode_bad_contract_and_facade(server_factory):
    with server_factory(FLEXIV, horizon=3) as (ready, _, _):
        remote = connect(ready["endpoint"])
        spec = get(FLEXIV)
        factory = get_runtime_factory(spec.runtime_id)
        env = RuntimeV2SimBackendAdapter(
            remote,
            action_adapter=factory.action_adapter,
            embodiment=get_embodiment(spec.embodiment_name),
            primary_robot=factory.primary_robot,
            owns_runtime=True,
        )
        try:
            with pytest.raises(RemoteError, match="NOT_RESET"):
                remote.robot_state("right")
            env.reset(seed=0)
            client = remote.client
            command = hold_umi_action()
            request = pb.StepRequest(
                boot_id=client.boot_id,
                episode_id=client.episode_id,
                expected_step=client.control_step,
                command=pb.Action(
                    values=encode_tensor(command.values), contract=command.contract, frame=command.frame
                ),
            )
            # Facade converts all-zero UMI input exactly once into valid identity rotations.
            assert env.step(np.zeros(20))[3] is False
            with pytest.raises(grpc.RpcError) as exc:
                client.stub.Step(request, timeout=5)
            assert exc.value.code() == grpc.StatusCode.FAILED_PRECONDITION
            assert "STEP_CONFLICT" in exc.value.details()
            assert remote.render().control_step == 1
            env.reset(seed=1)
            with pytest.raises(grpc.RpcError, match="EPISODE_MISMATCH"):
                client.stub.Step(request, timeout=5)
            with pytest.raises(ValueError, match="contract"):
                client.step(command.values, contract="wrong", frame=command.frame)
            with pytest.raises(NotImplementedError):
                remote.reset(options={"task": "arbitrary"})
            with pytest.raises(NotImplementedError):
                remote.get_state()
            with pytest.raises(KeyError):
                remote.robot_state("unknown")
        finally:
            env.close()
            env.close()


def test_after_execution_deadline_invalidates_client_and_never_retries(server_factory):
    with server_factory(fault=True) as (ready, _, folder):
        client = Client(ready["endpoint"])
        client.reset()
        client.timeout = 0.15
        command = hold_action()
        with pytest.raises(RemoteError, match="DEADLINE_EXCEEDED"):
            client.step(command.values, contract=command.contract, frame=command.frame)
        with pytest.raises(RemoteError, match="CLIENT_UNUSABLE"):
            client.step(command.values, contract=command.contract, frame=command.frame)
        # CPU/query-world initialization can outlast a fixed sleep. Poll only
        # the read-only descriptor until the uncertain writer has settled;
        # never retry Step after its deadline.
        deadline = time.monotonic() + 5
        while True:
            try:
                client.stub.Describe(pb.DescribeRequest(protocol_major=PROTOCOL_MAJOR), timeout=0.2)
                break
            except grpc.RpcError as error:
                assert error.code() in {grpc.StatusCode.RESOURCE_EXHAUSTED, grpc.StatusCode.DEADLINE_EXCEEDED}
                assert time.monotonic() < deadline, "uncertain writer did not settle"
                time.sleep(0.02)
        executed = [json.loads(line) for line in (folder / "executed.jsonl").read_text().splitlines()]
        assert len(executed) == 1 and executed[0]["control_step"] == 1
        with pytest.raises(grpc.RpcError, match="FAULTED"):
            client.stub.Step(
                pb.StepRequest(
                    boot_id=client.boot_id,
                    episode_id=client.episode_id,
                    expected_step=1,
                    command=pb.Action(
                        values=encode_tensor(command.values), contract=command.contract, frame=command.frame
                    ),
                ),
                timeout=2,
            )
        client.close()


def test_busy_and_restart_boot_rejection(server_factory):
    with server_factory(fault=True) as (ready, _, folder):
        client = Client(ready["endpoint"])
        client.reset()
        command = hold_action()
        pending = client.stub.Step.future(
            pb.StepRequest(
                boot_id=client.boot_id,
                episode_id=client.episode_id,
                expected_step=0,
                command=pb.Action(
                    values=encode_tensor(command.values), contract=command.contract, frame=command.frame
                ),
            ),
            timeout=5,
        )
        deadline = time.monotonic() + 3
        while not (folder / "executed.jsonl").exists():
            assert time.monotonic() < deadline
            time.sleep(0.01)
        with pytest.raises(grpc.RpcError) as exc:
            client.stub.Reset(
                pb.ResetRequest(
                    boot_id=client.boot_id,
                    expected_episode_id=client.episode_id,
                    seed=1,
                ),
                timeout=2,
            )
        assert exc.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
        assert decode(pending.result().payload)["result"].fields["truncated"] is False
        old_boot = client.boot_id
        client.close()
    with server_factory() as (ready, _, _):
        with Client(ready["endpoint"]) as fresh:
            assert fresh.boot_id != old_boot
            with pytest.raises(grpc.RpcError, match="BOOT_MISMATCH"):
                fresh.stub.Reset(pb.ResetRequest(boot_id=old_boot, seed=0), timeout=2)


def test_killed_server_is_transport_error_not_a_task_result(server_factory):
    with server_factory() as (ready, process, _):
        with connect(ready["endpoint"]) as remote:
            remote.reset()
            process.kill()
            process.wait(timeout=5)
            with pytest.raises(RemoteError, match="UNAVAILABLE"):
                remote.step(hold_action())
            with pytest.raises(RemoteError, match="CLIENT_UNUSABLE"):
                remote.robot_state("left")


@pytest.mark.parametrize("mode", ["position", "velocity"])
def test_explicit_joint_modes_cross_the_same_tcp_boundary(server_factory, mode):
    from alpha_gym.simulations.controllers import JOINT_POSITION, JOINT_VELOCITY, JointTarget, joint_command

    with server_factory(FRANKA, horizon=5, control_mode=mode) as (ready, _, _):
        local = PyBulletProvider(FRANKA, horizon=5, control_mode=mode)
        try:
            with connect(ready["endpoint"]) as remote:
                remote.reset(seed=0)
                local.reset(0)
                for _ in range(5):
                    targets = {}
                    for name in remote.robot_names:
                        values = remote.robot_state(name).qpos.copy() if mode == "position" else np.zeros(7)
                        if name == "left":
                            values[0] += 0.005 if mode == "position" else 0.1
                        targets[name] = JointTarget(mode, values, 0.08, 3.0)
                    command = joint_command(targets)
                    expected = JOINT_POSITION if mode == "position" else JOINT_VELOCITY
                    assert command.contract == expected
                    local.validate_action(command.values, command.contract, command.frame)
                    equal(
                        remote.step(command),
                        from_wire(local.step(command.values, command.contract, command.frame)["result"]),
                    )
        finally:
            local.close()
