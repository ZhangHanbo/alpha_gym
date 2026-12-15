"""One synchronous controller; ambiguous writes invalidate the client."""

from __future__ import annotations

import math
import threading
import weakref
from typing import Any

import grpc
import numpy as np

from . import remote_sim_pb2 as pb
from . import remote_sim_pb2_grpc as rpc
from .codec import MAX_MESSAGE_BYTES, check_size, decode, encode_tensor

PROTOCOL_MAJOR = 1
CHANNEL_OPTIONS = (
    ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
    ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
    ("grpc.enable_retries", 0),
    ("grpc.enable_http_proxy", 0),
)


class RemoteError(RuntimeError):
    def __init__(self, code: str, detail: str, *, write_rejected: bool = False) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.write_rejected = write_rejected


class Client:
    def __init__(self, endpoint: str, *, timeout: float = 30.0, reset_timeout: float | None = None) -> None:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        if reset_timeout is not None and (not math.isfinite(reset_timeout) or reset_timeout <= 0):
            raise ValueError("reset_timeout must be finite and positive")
        self.endpoint = endpoint
        self.timeout = timeout
        self.reset_timeout = reset_timeout
        self.channel = grpc.insecure_channel(endpoint, options=CHANNEL_OPTIONS)
        self.stub = rpc.RemoteSimStub(self.channel)
        self._lock = threading.Lock()
        self._lease_stop = threading.Event()
        self._lease_thread: threading.Thread | None = None
        self.closed = False
        self.failed = False
        self.episode_id = ""
        self.control_step = 0
        self.physics_step = 0
        self.sim_time = 0.0
        self.payload: dict[str, Any] | None = None
        try:
            reply = self._call(self.stub.Describe, pb.DescribeRequest(protocol_major=PROTOCOL_MAJOR))
            if reply.protocol_major != PROTOCOL_MAJOR:
                raise RemoteError("PROTOCOL_MISMATCH", "unsupported protocol version")
            self.boot_id = reply.boot_id
            self.descriptor = decode(reply.descriptor)
            duration = self.descriptor.get("episode_lease_seconds")
            self._lease_seconds = (
                duration
                if type(duration) in (float, int) and math.isfinite(duration) and duration > 0
                else None
            )
        except Exception:
            self.channel.close()
            raise

    def _ensure_usable(self) -> None:
        if self.closed or self.failed:
            raise RemoteError("CLIENT_UNUSABLE", "reconnect and reset; restart the server if it is faulted")

    def _call(self, method: Any, request: Any, *, write: bool = False, timeout: float | None = None) -> Any:
        self._ensure_usable()
        check_size(request)
        try:
            return method(request, timeout=self.timeout if timeout is None else timeout, wait_for_ready=False)
        except grpc.RpcError as exc:
            code = exc.code()
            known_rejection = code in {
                grpc.StatusCode.INVALID_ARGUMENT,
                grpc.StatusCode.FAILED_PRECONDITION,
            } or (
                code == grpc.StatusCode.RESOURCE_EXHAUSTED
                and ("alpha-gym-dispatch", "rejected") in (exc.trailing_metadata() or ())
            )
            if write and not known_rejection:
                self.failed = True
                self.payload = None
                self._lease_stop.set()
            raise RemoteError(
                code.name,
                exc.details() or "RPC failed",
                write_rejected=write and known_rejection,
            ) from exc

    @staticmethod
    def _renew_while_open(reference, stopped: threading.Event, interval: float) -> None:
        while not stopped.wait(interval):
            client = reference()
            if client is None:
                return
            try:
                if client._lock.acquire(blocking=False):
                    try:
                        if stopped.is_set():
                            return
                        client._call(
                            client.stub.RenewLease,
                            pb.RenewLeaseRequest(boot_id=client.boot_id, episode_id=client.episode_id),
                            timeout=min(client.timeout, interval, 2.0),
                        )
                    finally:
                        client._lock.release()
            except ValueError:
                return  # The underlying transport was closed directly.
            except RemoteError as error:
                if error.code in {"FAILED_PRECONDITION", "UNIMPLEMENTED", "CLIENT_UNUSABLE"}:
                    return
            finally:
                del client

    def _start_lease(self) -> None:
        if self._lease_seconds is None:
            return
        if self._lease_thread is None or not self._lease_thread.is_alive():
            self._lease_thread = threading.Thread(
                target=self._renew_while_open,
                args=(weakref.ref(self), self._lease_stop, self._lease_seconds / 3),
                name="remotesim-lease",
                daemon=True,
            )
            self._lease_thread.start()

    def _accept(self, reply: pb.Reply, *, reset: bool = False) -> dict[str, Any]:
        try:
            if reply.boot_id != self.boot_id or not reply.episode_id:
                raise ValueError("response boot/episode mismatch")
            if not reset and reply.episode_id != self.episode_id:
                raise ValueError("response episode mismatch")
            if not reset and reply.control_step != self.control_step + 1:
                raise ValueError("response control step mismatch")
            if not math.isfinite(reply.sim_time) or reply.sim_time < 0:
                raise ValueError("invalid simulation time")
            payload = decode(reply.payload)
            if not isinstance(payload, dict):
                raise ValueError("state payload must be a mapping")
        except Exception as exc:
            self.failed = True
            self.payload = None
            self._lease_stop.set()
            raise RemoteError("INVALID_RESPONSE", str(exc)) from exc
        self.episode_id = reply.episode_id
        self.control_step = reply.control_step
        self.physics_step = reply.physics_step
        self.sim_time = reply.sim_time
        self.payload = payload
        return payload

    def reset(self, *, seed: int = 0) -> dict[str, Any]:
        if not isinstance(seed, int) or not 0 <= seed < 2**63:
            raise ValueError("seed must be a nonnegative int64")
        with self._lock:
            reply = self._call(
                self.stub.Reset,
                pb.ResetRequest(
                    boot_id=self.boot_id,
                    expected_episode_id=self.episode_id,
                    seed=seed,
                    lease_enabled=self._lease_seconds is not None,
                ),
                write=True,
                timeout=self.reset_timeout,
            )
            payload = self._accept(reply, reset=True)
            self._start_lease()
            return payload

    def step(self, values: np.ndarray, *, contract: str, frame: str) -> dict[str, Any]:
        with self._lock:
            self._ensure_usable()
            if not self.episode_id:
                raise RemoteError("NOT_RESET", "reset before step")
            action = np.asarray(values)
            spec = self.descriptor["action"]
            if (
                contract != spec["contract"]
                or frame != spec["frame"]
                or action.shape != (spec["dim"],)
                or not np.isfinite(action).all()
            ):
                raise ValueError("action does not match the declared finite contract/frame/shape")
            reply = self._call(
                self.stub.Step,
                pb.StepRequest(
                    boot_id=self.boot_id,
                    episode_id=self.episode_id,
                    expected_step=self.control_step,
                    command=pb.Action(values=encode_tensor(action), contract=contract, frame=frame),
                ),
                write=True,
            )
            return self._accept(reply)

    def render(self, camera: str = "base_0_rgb") -> Any:
        with self._lock:
            self._ensure_usable()
            if not self.episode_id:
                raise RemoteError("NOT_RESET", "reset before render")
            reply = self._call(
                self.stub.Render,
                pb.RenderRequest(
                    boot_id=self.boot_id,
                    episode_id=self.episode_id,
                    expected_step=self.control_step,
                    camera=camera,
                ),
            )
            if (
                reply.boot_id != self.boot_id
                or reply.episode_id != self.episode_id
                or reply.control_step != self.control_step
                or reply.physics_step != self.physics_step
            ):
                raise RemoteError("FRAME_MISMATCH", "render changed state or returned a stale frame")
            return decode(reply.payload)

    def close(self) -> None:
        self._lease_stop.set()
        with self._lock:
            if self.closed:
                return
            try:
                if not self.failed:
                    self._call(
                        self.stub.Close,
                        pb.CloseRequest(
                            boot_id=self.boot_id,
                            episode_id=self.episode_id,
                        ),
                        write=True,
                    )
            finally:
                self.closed = True
                self.payload = None
                self.channel.close()

    def __enter__(self) -> Client:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc is None:
            self.close()
        else:
            try:
                self.close()
            except RemoteError:
                pass
