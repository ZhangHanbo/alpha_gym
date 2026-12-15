"""One RemoteSim provider owned exclusively by the serve() calling thread."""

from __future__ import annotations

import math
import os
import queue
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any, Protocol

import grpc
import numpy as np

from . import remote_sim_pb2 as pb
from . import remote_sim_pb2_grpc as rpc
from .client import CHANNEL_OPTIONS, PROTOCOL_MAJOR
from .codec import Record, check_size, decode_tensor, encode


class Provider(Protocol):
    def describe(self) -> dict[str, Any]: ...
    def reset(self, seed: int) -> dict[str, Any]: ...
    def validate_action(self, values: np.ndarray, contract: str, frame: str) -> None: ...
    def step(self, values: np.ndarray, contract: str, frame: str) -> dict[str, Any]: ...
    def render(self, camera: str) -> Record: ...
    def clock(self) -> tuple[int, int, float]: ...
    def close(self) -> None: ...


class Rejected(Exception):
    def __init__(self, code: grpc.StatusCode, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass
class Job:
    method: str
    request: Any
    context: Any
    future: Future


class _Service(rpc.RemoteSimServicer):
    def __init__(self, provider: Provider, *, keep_alive: bool, lease_seconds: float) -> None:
        self.provider = provider
        self.keep_alive = keep_alive
        self.boot_id = uuid.uuid4().hex
        self.episode_id = ""
        self.lease_seconds = lease_seconds
        self.lease_deadline: float | None = None
        self.finished = False
        self.faulted = False
        self.closed = False
        self.pending: queue.Queue[Job] = queue.Queue(maxsize=1)
        self.busy = threading.Lock()
        self.descriptor = provider.describe()
        if keep_alive:
            self.descriptor = {
                **self.descriptor,
                "capabilities": {**self.descriptor.get("capabilities", {}), "close_releases_episode": True},
                "episode_lease_seconds": lease_seconds,
            }

    def _dispatch(self, method: str, request: Any, context: Any) -> Any:
        if not self.busy.acquire(blocking=False):
            # RESOURCE_EXHAUSTED can also be generated in transit after a committed step.
            context.set_trailing_metadata((("alpha-gym-dispatch", "rejected"),))
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "BUSY: only one operation at a time")
        job = Job(method, request, context, Future())
        self.pending.put_nowait(job)
        while context.is_active():
            try:
                return job.future.result(timeout=0.05)
            except TimeoutError:
                continue
            except Rejected as exc:
                context.abort(exc.code, str(exc))
        context.abort(grpc.StatusCode.CANCELLED, "caller stopped waiting; execution may have occurred")

    def Describe(self, request: Any, context: Any) -> Any:
        return self._dispatch("Describe", request, context)

    def Reset(self, request: Any, context: Any) -> Any:
        return self._dispatch("Reset", request, context)

    def Step(self, request: Any, context: Any) -> Any:
        return self._dispatch("Step", request, context)

    def Render(self, request: Any, context: Any) -> Any:
        return self._dispatch("Render", request, context)

    def Close(self, request: Any, context: Any) -> Any:
        return self._dispatch("Close", request, context)

    def RenewLease(self, request: Any, context: Any) -> Any:
        return self._dispatch("RenewLease", request, context)

    def _release_episode(self) -> None:
        self.episode_id = ""
        self.finished = False
        self.lease_deadline = None

    def _renew_lease(self) -> None:
        if self.lease_deadline is not None:
            self.lease_deadline = monotonic() + self.lease_seconds

    def _require(self, condition: bool, message: str) -> None:
        if not condition:
            raise Rejected(grpc.StatusCode.FAILED_PRECONDITION, message)

    def _reply(self, payload: Any) -> pb.Reply:
        control, physics, sim_time = self.provider.clock()
        reply = pb.Reply(
            boot_id=self.boot_id,
            episode_id=self.episode_id,
            control_step=control,
            physics_step=physics,
            sim_time=sim_time,
            payload=encode(payload),
        )
        check_size(reply)
        return reply

    def _execute(self, job: Job) -> Any:
        method, request = job.method, job.request
        self._require(not self.closed, "CLOSED")
        if method == "Describe":
            self._require(request.protocol_major == PROTOCOL_MAJOR, "PROTOCOL_MISMATCH")
            return pb.DescribeReply(
                protocol_major=PROTOCOL_MAJOR,
                boot_id=self.boot_id,
                descriptor=encode(
                    {**self.descriptor, "episode_busy": bool(self.episode_id)}
                    if "managed" in self.descriptor
                    else self.descriptor
                ),
            )
        self._require(request.boot_id == self.boot_id, "BOOT_MISMATCH: restart and reconnect")
        if self.lease_deadline is not None and monotonic() >= self.lease_deadline:
            self._release_episode()
        if method == "Close":
            self._require(request.episode_id == self.episode_id, "EPISODE_MISMATCH")
            if self.keep_alive:
                self._release_episode()
            else:
                self.closed = True
            return pb.CloseReply()
        self._require(not self.faulted, "FAULTED: restart service")
        if method == "Reset":
            if request.expected_episode_id != self.episode_id:
                if self.lease_deadline is not None and not request.expected_episode_id:
                    remaining = max(0.0, self.lease_deadline - monotonic())
                    raise Rejected(
                        grpc.StatusCode.FAILED_PRECONDITION,
                        f"EPISODE_MISMATCH: a controller holds the worker lease for {remaining:.1f}s. "
                        "Stop that session or retry after its lease expires.",
                    )
                self._require(False, "EPISODE_MISMATCH: reconnect and reset")
            if request.seed < 0:
                raise Rejected(grpc.StatusCode.INVALID_ARGUMENT, "seed must be nonnegative")
            # From this boundary on, any exception can leave an uncertain world.
            payload = self.provider.reset(request.seed)
            self.episode_id = uuid.uuid4().hex
            self.finished = False
            if self.keep_alive and request.lease_enabled:
                self.lease_deadline = monotonic() + self.lease_seconds
            return self._reply(payload)
        self._require(bool(self.episode_id), "NOT_RESET")
        self._require(request.episode_id == self.episode_id, "EPISODE_MISMATCH")
        if method == "RenewLease":
            self._require(self.lease_deadline is not None, "LEASE_UNAVAILABLE")
            return pb.RenewLeaseReply()
        self._require(request.expected_step == self.provider.clock()[0], "STEP_CONFLICT")
        if method == "Render":
            if request.camera not in self.descriptor["cameras"]:
                raise Rejected(grpc.StatusCode.INVALID_ARGUMENT, "unknown camera")
            before = self.provider.clock()
            frame = self.provider.render(request.camera)
            if self.provider.clock() != before:
                raise RuntimeError("render advanced the world")
            if (frame.fields["control_step"], frame.fields["physics_step"]) != before[:2]:
                raise RuntimeError("camera returned a stale frame")
            return self._reply(frame)
        self._require(not self.finished, "EPISODE_FINISHED: reset required")
        try:
            command = request.command
            values = decode_tensor(command.values)
            self.provider.validate_action(values, command.contract, command.frame)
        except (ValueError, TypeError) as exc:
            raise Rejected(grpc.StatusCode.INVALID_ARGUMENT, str(exc)) from exc
        previous_step = self.provider.clock()[0]
        payload = self.provider.step(values, command.contract, command.frame)
        if self.provider.clock()[0] != previous_step + 1:
            raise RuntimeError("one Step must execute exactly one control step")
        result = payload["result"]
        self.finished = bool(result.fields["terminated"] or result.fields["truncated"])
        return self._reply(payload)

    def process(self, job: Job) -> None:
        try:
            if not job.context.is_active():
                raise Rejected(grpc.StatusCode.CANCELLED, "cancelled before execution")
            reply = self._execute(job)
            if job.method in {"Reset", "Step"} and not job.context.is_active():
                if self.lease_deadline is not None:
                    # The provider completed and its clock/receipt were checked. Fence
                    # the uncertain caller and allow a new owner to reset the world.
                    self._release_episode()
                else:
                    self.faulted = True
            elif job.method in {"Reset", "Step", "Render", "RenewLease"}:
                self._renew_lease()
            job.future.set_result(reply)
        except Rejected as exc:
            job.future.set_exception(exc)
        except Exception as exc:
            self.faulted = True
            job.future.set_exception(Rejected(grpc.StatusCode.INTERNAL, f"RUNTIME_FAULT: {exc}"))
        finally:
            self.busy.release()


def serve(
    factory: Callable[[], Provider],
    endpoint: str = "127.0.0.1:50051",
    *,
    ready: Callable[[int, str], None] | None = None,
    stop: threading.Event | None = None,
    idle: Callable[[Provider], None] | None = None,
    keep_alive: bool = False,
    lease_seconds: float = 60.0,
) -> None:
    """Run on the simulation thread, with an optional idle callback that cannot advance physics.

    By default Close shuts down the server. With keep_alive, Close or a negotiated lease's
    expiry releases the episode. RenewLease does not read or advance the provider.
    """
    if not math.isfinite(lease_seconds) or lease_seconds <= 0:
        raise ValueError("lease_seconds must be finite and positive")
    provider = factory()
    server = None
    pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="sim-rpc")
    try:
        service = _Service(provider, keep_alive=keep_alive, lease_seconds=lease_seconds)
        managed = None
        if config := os.environ.get("ALPHA_GYM_MANAGED_RUN"):
            from .managed_runtime import WorkerStatus

            managed = WorkerStatus(Path(config))
            service.descriptor = {**service.descriptor, "managed": managed.identity}
        server = grpc.server(pool, options=CHANNEL_OPTIONS, maximum_concurrent_rpcs=4)
        rpc.add_RemoteSimServicer_to_server(service, server)
        port = server.add_insecure_port(endpoint)
        if not port:
            raise RuntimeError(f"cannot bind {endpoint}")
        server.start()
        if ready:
            ready(port, service.boot_id)
        while not service.closed and not (stop and stop.is_set()):
            if managed is not None:
                managed.update(service, port)
                if service.closed:
                    break
            try:
                job = service.pending.get(timeout=0.1)
            except queue.Empty:
                if idle is not None:
                    before = provider.clock()
                    idle(provider)
                    if provider.clock() != before:
                        raise RuntimeError("idle callback advanced the world")
                continue
            service.process(job)
    finally:
        if server:
            server.stop(1.0).wait()
        provider.close()
        pool.shutdown(wait=True)
