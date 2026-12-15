from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from contextlib import contextmanager
from threading import Event
from time import monotonic, sleep

import numpy as np
import pytest

grpc = pytest.importorskip("grpc")

from alpha_gym.remote import Client, RemoteError, connect
from alpha_gym.remote import remote_sim_pb2 as pb
from alpha_gym.remote.codec import Record
from alpha_gym.remote.server import serve


class Provider:
    def __init__(self):
        self.control_step = 0
        self.closed = False

    def describe(self):
        return {"action": {"contract": "test", "frame": "joint", "dim": 1}, "capabilities": {"test": True}}

    def reset(self, seed):
        self.control_step = 0
        return {"seed": seed}

    def validate_action(self, values, contract, frame):
        assert values.shape == (1,) and contract == "test" and frame == "joint"

    def step(self, values, contract, frame):
        self.control_step += 1
        return {"result": Record("StepResult", {"terminated": True, "truncated": False})}

    def render(self, camera):
        raise AssertionError("This provider has no cameras")

    def clock(self):
        return self.control_step, self.control_step, self.control_step * 0.1

    def close(self):
        self.closed = True


@contextmanager
def running_server(**options):
    provider = Provider()
    ready: Future[tuple[int, str]] = Future()
    stop = Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        stopped = executor.submit(
            serve,
            lambda: provider,
            "127.0.0.1:0",
            ready=lambda port, boot_id: ready.set_result((port, boot_id)),
            stop=stop,
            **options,
        )
        try:
            port, boot_id = ready.result(timeout=5)
            yield f"127.0.0.1:{port}", boot_id, provider, stopped
        finally:
            stop.set()
            stopped.result(timeout=5)


def test_close_shuts_down_default_server():
    with running_server() as (endpoint, _, provider, stopped):
        with Client(endpoint) as client:
            assert client.descriptor["capabilities"] == {"test": True}
            client.reset()
        stopped.result(timeout=5)
        assert provider.closed


def test_reusable_close_releases_only_the_owned_episode():
    with running_server(keep_alive=True) as (endpoint, boot_id, provider, stopped):
        with Client(endpoint) as owner:
            assert owner.descriptor["capabilities"] == {"test": True, "close_releases_episode": True}
            owner.reset(seed=4)
            first_episode = owner.episode_id
            owner.step(np.array([0.0]), contract="test", frame="joint")
            contender = Client(endpoint)
            try:
                with pytest.raises(RemoteError, match="EPISODE_MISMATCH"):
                    contender.reset()
                with pytest.raises(RemoteError, match="EPISODE_MISMATCH"):
                    contender.close()
            finally:
                contender.channel.close()
            assert provider.control_step == 1

        assert not provider.closed and not stopped.done()
        assert provider.control_step == 1
        with Client(endpoint) as next_owner:
            assert next_owner.boot_id == boot_id
            assert next_owner.reset(seed=7) == {"seed": 7}
            assert next_owner.episode_id != first_episode and next_owner.control_step == 0
            with pytest.raises(grpc.RpcError, match="EPISODE_MISMATCH"):
                next_owner.stub.Close(pb.CloseRequest(boot_id=boot_id, episode_id=first_episode), timeout=2)
            next_owner.step(np.array([0.0]), contract="test", frame="joint")

    assert provider.closed


def test_keep_alive_lease_prevents_stealing_and_releases_an_abandoned_episode():
    lease_seconds = 0.3
    with running_server(keep_alive=True, lease_seconds=lease_seconds) as running:
        endpoint, boot_id, provider, stopped = running
        owner = Client(endpoint)
        owner.reset(seed=4)
        old_episode = owner.episode_id
        assert owner.descriptor["episode_lease_seconds"] == lease_seconds
        with Client(endpoint) as next_owner:
            # A connected idle client renews the lease without stepping the world.
            sleep(lease_seconds * 1.5)
            with pytest.raises(RemoteError, match="holds the worker lease") as rejection:
                next_owner.reset()
            assert rejection.value.write_rejected
            assert provider.control_step == 0

            owner.channel.close()  # Simulate loss of transport without the Close RPC.
            deadline = monotonic() + 3
            while True:
                try:
                    assert next_owner.reset(seed=7) == {"seed": 7}
                    break
                except RemoteError as error:
                    assert "holds the worker lease" in str(error) and monotonic() < deadline
                    sleep(0.03)
            assert not stopped.done() and next_owner.boot_id == boot_id
            assert next_owner.episode_id != old_episode
            with pytest.raises(grpc.RpcError, match="EPISODE_MISMATCH"):
                next_owner.stub.RenewLease(pb.RenewLeaseRequest(boot_id=boot_id, episode_id=old_episode))
            with pytest.raises(grpc.RpcError, match="EPISODE_MISMATCH"):
                next_owner.stub.Reset(pb.ResetRequest(boot_id=boot_id, expected_episode_id=old_episode))
            next_owner.step(np.zeros(1), contract="test", frame="joint")


def test_keep_alive_preserves_legacy_reset_without_lease_negotiation():
    with running_server(keep_alive=True, lease_seconds=0.05) as (endpoint, boot_id, _, _):
        owner = Client(endpoint)
        try:
            reset = owner.stub.Reset(pb.ResetRequest(boot_id=boot_id, seed=5))
            sleep(0.1)
            with pytest.raises(grpc.RpcError, match="EPISODE_MISMATCH"):
                owner.stub.Reset(pb.ResetRequest(boot_id=boot_id, seed=6))
            owner.stub.Close(pb.CloseRequest(boot_id=boot_id, episode_id=reset.episode_id))
        finally:
            owner.channel.close()


def test_ambiguous_write_releases_negotiated_lease_only_after_execution(monkeypatch):
    entered, release = Event(), Event()
    step = Provider.step

    def delayed_step(provider, values, contract, frame):
        entered.set()
        assert release.wait(5)
        return step(provider, values, contract, frame)

    monkeypatch.setattr(Provider, "step", delayed_step)
    with running_server(keep_alive=True) as (endpoint, boot_id, provider, _):
        owner = Client(endpoint, timeout=0.15)
        owner.reset()
        old_episode = owner.episode_id
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                result = executor.submit(owner.step, np.zeros(1), contract="test", frame="joint")
                try:
                    assert entered.wait(2)
                    with pytest.raises(RemoteError, match="DEADLINE_EXCEEDED") as uncertain:
                        result.result(timeout=3)
                    assert not uncertain.value.write_rejected and owner.failed
                    with pytest.raises(grpc.RpcError, match="BUSY"):
                        owner.stub.Reset(pb.ResetRequest(boot_id=boot_id, lease_enabled=True))
                finally:
                    release.set()
            deadline = monotonic() + 3
            while provider.control_step == 0 and monotonic() < deadline:
                sleep(0.02)
            assert provider.control_step == 1
            while True:
                try:
                    owner.stub.Describe(pb.DescribeRequest(protocol_major=1), timeout=0.2)
                    break
                except grpc.RpcError as error:
                    assert error.code() == grpc.StatusCode.RESOURCE_EXHAUSTED and monotonic() < deadline
                    sleep(0.02)
        finally:
            owner.close()
        with Client(endpoint) as fresh:
            assert fresh.reset(seed=5) == {"seed": 5}
            assert fresh.episode_id != old_episode and fresh.boot_id == boot_id


@pytest.fixture
def delayed_reset(monkeypatch):
    entered, release = Event(), Event()
    reset = Provider.reset

    def wait_for_release(provider, seed):
        entered.set()
        if not release.wait(timeout=5):
            raise RuntimeError("Test did not release the pending Reset")
        return {"observation": reset(provider, seed)}

    monkeypatch.setattr(Provider, "reset", wait_for_release)
    yield entered, release
    release.set()


def test_reset_can_outlast_the_regular_rpc_deadline(delayed_reset):
    entered, release = delayed_reset
    with running_server() as (endpoint, _, _, _):
        with connect(endpoint, timeout=0.25, reset_timeout=3.0) as runtime:
            with ThreadPoolExecutor(max_workers=1) as executor:
                result = executor.submit(runtime.reset, seed=7)
                try:
                    assert entered.wait(timeout=1)
                    with pytest.raises(TimeoutError):
                        result.result(timeout=0.4)
                finally:
                    release.set()
                assert result.result(timeout=1) == {"seed": 7}
            assert runtime.client.timeout == 0.25


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_reset_timeout_must_be_positive_and_finite(timeout):
    with pytest.raises(ValueError, match="reset_timeout must be finite and positive"):
        Client("unused", reset_timeout=timeout)


def test_reply_larger_than_client_receive_limit_is_an_uncertain_write(monkeypatch):
    from alpha_gym.remote import client as transport

    with running_server(keep_alive=True) as (endpoint, _, provider, _):
        step = provider.step

        def oversized(*args):
            return {**step(*args), "state": np.zeros(2048)}

        monkeypatch.setattr(provider, "step", oversized)
        limits = tuple(
            (key, 1000 if key == "grpc.max_receive_message_length" else value)
            for key, value in transport.CHANNEL_OPTIONS
        )
        monkeypatch.setattr(transport, "CHANNEL_OPTIONS", limits)
        with Client(endpoint) as client:
            client.reset(seed=4)
            with pytest.raises(RemoteError) as raised:
                client.step(np.zeros(1), contract="test", frame="joint")
            assert raised.value.code == "RESOURCE_EXHAUSTED"
            assert not raised.value.write_rejected and client.failed
            assert provider.control_step == 1 and client.control_step == 0
            with pytest.raises(RemoteError, match="CLIENT_UNUSABLE"):
                client.step(np.zeros(1), contract="test", frame="joint")


def test_busy_rejection_is_certified_before_dispatch(delayed_reset):
    entered, release = delayed_reset
    with running_server(keep_alive=True) as (endpoint, _, provider, _):
        owner = Client(endpoint)
        contender = Client(endpoint)
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                resetting = executor.submit(owner.reset, seed=4)
                try:
                    assert entered.wait(2)
                    with pytest.raises(RemoteError, match="BUSY") as rejection:
                        contender.reset(seed=7)
                    assert rejection.value.write_rejected
                    assert not contender.failed
                finally:
                    release.set()
                assert resetting.result(timeout=2)["observation"] == {"seed": 4}
            owner.close()
            assert contender.reset(seed=7)["observation"] == {"seed": 7}
            assert provider.control_step == 0
        finally:
            owner.close()
            contender.close()


def test_managed_service_only_retires_own_idle_launch(monkeypatch, tmp_path):
    import json

    run = tmp_path / "owned"
    run.mkdir()
    config = run / "start.json"
    identity = {"release": "version", "owner": "profile"}
    config.write_text(json.dumps({"identity": identity}))
    monkeypatch.setenv("ALPHA_GYM_MANAGED_RUN", str(config))
    with running_server(keep_alive=True) as (endpoint, boot_id, provider, stopped):
        with Client(endpoint) as owner:
            assert owner.descriptor["managed"] == identity
            owner.reset()
            probe = Client(endpoint)
            try:
                assert probe.descriptor["episode_busy"]
            finally:
                probe.channel.close()
            (run / "retire").write_text("owned")
            owner.step(np.array([0.0]), contract="test", frame="joint")
            assert not provider.closed
            assert json.loads((run / "status.json").read_text())["boot"] == boot_id
        stopped.result(timeout=5)
        assert provider.closed
