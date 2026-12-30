"""One isolated, cancellable simulation replay per dashboard, independent of Live."""

from __future__ import annotations

import json
from multiprocessing import Pipe
from pathlib import Path
from tempfile import TemporaryFile
from threading import Condition, Lock, Thread
from uuid import uuid4

_ACTIVE = ("starting", "running", "paused")


class _Job:
    def __init__(self, runtime, episode: Path):
        self.episode = episode.absolute()
        self.runtime = runtime
        try:
            meta = json.loads((episode / "metadata.json").read_bytes())
            result = json.loads((episode / "result.json").read_bytes())
            self.environment = meta["row"]["case"]["env_id"]
            self.digest = result["digest"]
            steps = result["steps"]
            if (
                meta["schema"] not in {"alpha_gym.tamp/v1", "alpha_gym.trace/v2"}
                or type(steps) is not int
                or steps < 0
            ):
                raise ValueError
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError("Replay requires a sealed Data Engine episode.") from exc
        self.id = uuid4().hex
        self.state: dict = dict(
            id=self.id, status="starting", step=-1, steps=steps, divergence=None, error=None, maxError=0.0
        )
        self.changed = Condition()
        self.worker = None
        # An anonymous spool allows long trajectories without putting the JPEGs in RAM
        # or creating any files inside the checksummed source episode.
        self.cache = TemporaryFile()
        self.frames: list[dict[str, tuple[int, int]]] = []
        self.thread = Thread(target=self._run, name="data-engine-replay", daemon=True)

    def snapshot(self):
        with self.changed:
            return self.state.copy()

    def _run(self):
        try:
            host, child = Pipe()
            with host:
                with child:
                    process = self.runtime.replay_worker(self.environment, child)
                    with self.changed:
                        if self.state["status"] == "cancelled":
                            return
                        process.start()
                        self.worker = process
                try:
                    host.send((str(self.episode), self.digest))
                    self._receive(host)
                finally:
                    process.join(timeout=1)
                    if process.is_alive():
                        process.kill()
                        process.join()
            if process.exitcode:
                raise RuntimeError(f"Simulator exited with code {process.exitcode}.")
            self._finish("complete")
        except EOFError:
            self._finish("error", "The simulator exited before replay finished.")
        except Exception as error:
            self._finish("error", str(error) or type(error).__name__)

    def _finish(self, status, error=None):
        with self.changed:
            if self.state["status"] != "cancelled":
                self.state.update(status=status, error=error)

    def _receive(self, host):
        while True:
            if not host.poll(180):
                raise RuntimeError("Simulator did not respond during replay.")
            update = host.recv()
            if update is None:
                if self.state["step"] != self.state["steps"]:
                    raise RuntimeError("Replay ended before all actions were executed.")
                return
            if "error" in update:
                raise RuntimeError(update["error"])
            with self.changed:
                # One acknowledgement per frame. The child cannot advance while paused.
                self.changed.wait_for(lambda: self.state["status"] != "paused")
                if self.state["status"] == "cancelled":
                    return
                if update["step"] != len(self.frames):
                    raise RuntimeError("Out-of-order replay frame.")
                offsets = {}
                self.cache.seek(0, 2)
                for camera, jpeg in update.pop("images").items():
                    offsets[camera] = (self.cache.tell(), self.cache.write(jpeg))
                self.frames.append(offsets)
                self.state.update(update, status="running")
                host.send("next")

    def frame(self, step, camera):
        with self.changed:
            if self.cache.closed or type(step) is not int or not 0 <= step < len(self.frames):
                raise ValueError("Replay frame unavailable.")
            if not isinstance(camera, str) or camera not in self.frames[step]:
                raise ValueError("Unknown replay camera.")
            offset, size = self.frames[step][camera]
            self.cache.seek(offset)
            return self.cache.read(size)

    def command(self, command):
        if command not in ("pause", "resume"):
            raise ValueError("Unknown replay command.")
        with self.changed:
            if self.state["status"] not in _ACTIVE:
                raise RuntimeError("Replay is no longer active.")
            self.state["status"] = (
                "paused" if command == "pause" else ("starting" if not self.frames else "running")
            )
            self.changed.notify_all()
            return self.state.copy()

    def cancel(self):
        with self.changed:
            self.state["status"] = "cancelled"
            self.changed.notify_all()
            if self.worker and self.worker.is_alive():
                self.worker.terminate()
            self.cache.close()
            self.frames.clear()
        # Runtime discovery may still be probing. A cancelled job cannot launch a worker.
        if self.worker:
            self.thread.join(timeout=1)
            if self.worker.is_alive():
                self.worker.kill()
                self.thread.join(timeout=1)
        return self.snapshot()


class ReplayManager:
    """Serialize lifecycle changes while replaying and rendering in another process."""

    def __init__(self, env_runtime):
        self.runtime = env_runtime
        self._lock = Lock()
        self._job: _Job | None = None
        self._closed = False

    def _current(self, job_id):
        if self._job is None or self._job.id != job_id:
            raise ValueError("Unknown replay job.")
        return self._job

    def _start(self, episode):
        if self._closed or self.runtime is None:
            raise RuntimeError("Simulation replay is unavailable.")
        job = _Job(self.runtime, episode)
        if self._job:
            self._job.cancel()
        self._job = job
        job.thread.start()
        return job.snapshot()

    def start(self, episode: Path) -> dict:
        with self._lock:
            if self._job and self._job.snapshot()["status"] in _ACTIVE:
                raise RuntimeError("Stop the active replay before starting another one.")
            return self._start(episode)

    def status(self, job_id) -> dict:
        with self._lock:
            return self._current(job_id).snapshot()

    def command(self, job_id, command: str) -> dict:
        with self._lock:
            job = self._current(job_id)
            return self._start(job.episode) if command == "restart" else job.command(command)

    def stop(self, job_id) -> dict:
        with self._lock:
            return self._current(job_id).cancel()

    def frame(self, job_id, step: int, camera: str) -> bytes:
        with self._lock:
            return self._current(job_id).frame(step, camera)

    def close(self):
        with self._lock:
            self._closed = True
            if self._job:
                self._job.cancel()
                self._job = None
