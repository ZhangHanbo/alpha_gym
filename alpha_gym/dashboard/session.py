"""One dashboard simulation, its worker lifecycle, and immutable snapshots of worker state."""

from __future__ import annotations

import logging
import multiprocessing
import signal
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from threading import Condition, Event, Lock, Thread
from time import monotonic
from uuid import uuid4

from .agent import AgentController
from .dispatcher import REMOTE_DRAIN_TIMEOUT, Dispatcher, LiveError
from .dispatcher import _validate_command as _validate_command
from .dispatcher import _validate_env_command as _validate_env_command
from .legacy import MANISKILL_PROFILES, LegacyRecording
from .runtime import SimulatorProcess

_WORKER_EXIT_GRACE = 0.15

log = logging.getLogger(__name__)


@dataclass
class _Session:
    id: str
    profile: str
    connection: Connection
    process: BaseProcess | SimulatorProcess
    agent: AgentController
    last_request: float
    control_mode: str = "joint"
    state: str = "starting"
    frame: bytes | None = None
    frame_version: int = 0
    frame_received_at: float | None = None
    connection_closed_at: float | None = None
    error: str | None = None
    config: dict | None = None
    task: dict | None = None
    metadata: dict = field(default_factory=dict)
    take_id: str | None = None
    deferred: dict | None = None
    camera_command: dict | None = None
    frame_step: int | None = None
    recording_available: bool = False
    compatibility: LegacyRecording | None = None
    task_id: str | None = None
    launch_options: dict = field(default_factory=dict)

    control_token: str = field(default_factory=lambda: uuid4().hex)

    def rotate_control(self):
        # A new episode, owner, agent instruction or take invalidates every older tab.
        self.control_token = uuid4().hex

    @property
    def step(self):
        return self.metadata.get("step", self.metadata.get("episode", {}).get("controlStep", 0))

    def motion_binding(self):
        return {
            "takeId": self.take_id if self.recording else None,
            "episodeId": self.metadata.get("episodeId"),
            "expectedStep": self.step,
        }

    @property
    def recording(self):
        take = self.metadata.get("recording") or {}
        return (
            self.take_id is not None and take.get("id") == self.take_id and take.get("state") == "recording"
        )

    @property
    def recording_ready(self):
        ready = self.metadata.get("recordingReady", False)
        return (
            ready
            and self.recording_available
            and not self.recording
            and self.state == "ready"
            and self.step == self.frame_step == 0
            and self.frame is not None
            and not self.metadata.get("cameraError")
        )

    def clear_frame(self):
        self.frame = self.frame_step = self.frame_received_at = None

    def status(self) -> dict:
        status = {
            **self.metadata,
            "id": self.id,
            "profile": self.profile,
            "taskId": self.task_id,
            "launchOptions": dict(self.launch_options),
            "controlMode": self.control_mode,
            "state": self.state,
            "frameVersion": self.frame_version if self.frame is not None else 0,
            "frameAgeSeconds": (
                None if self.frame_received_at is None else monotonic() - self.frame_received_at
            ),
            "error": self.error,
        }
        if self.task is not None:
            status["task"] = self.task
        if self.frame_step is not None:
            status["frameStep"] = self.frame_step
        else:
            status.pop("frameStep", None)

        if self.control_mode == "native":
            status.update(
                controlToken=self.control_token,
                step=self.step,
                recordingAvailable=self.recording_available,
                recordingReady=self.recording_ready,
            )
            status.setdefault("recording", None)
            status.setdefault("lastRecording", None)
            if status.get("agentSkills"):
                status["agent"] = self.agent.describe()
        if self.compatibility:
            self.compatibility.describe(status)
        return status


def _run_worker(connection: Connection, profile: str, seed: int, control_mode: str = "joint") -> None:
    from alpha_gym.simulations.maniskill_replay.worker import _run_worker as run_simulator

    run_simulator(connection, profile, seed, control_mode)


def _recording_identity(settings, task, task_id, selections, config):
    """Allow only portable scene settings in a trajectory, excluding host credentials and paths."""
    profile = settings["id"]
    program_label = next(
        (
            choice["label"]
            for field in task.get("fields", ())
            if field["name"] == "task_id"
            for choice in field.get("choices", ())
            if choice["id"] == selections.get("task_id")
        ),
        None,
    )
    portable = (
        "control_mode",
        "direction",
        "task_id",
        "replica_index",
        "instance",
        "instance_id",
        "archive_sha256",
        "split",
        "init_mode",
        "horizon",
        "max_episode_steps",
        "cameras",
        "seed",
    )
    return {
        **({"case": config["case"], "purpose": "interactive"} if "case" in config else {}),
        "envId": profile,
        "taskId": task_id,
        "envLabel": settings.get("label", profile),
        "taskLabel": task.get("label", task_id),
        **({"programLabel": program_label} if program_label else {}),
        "options": {key: selections[key] for key in portable if key in selections},
    }


class LiveManager:
    """Serialize requests to one spawned worker and reap it after inactivity."""

    def __init__(
        self,
        *,
        idle_timeout: float = 30,
        worker=_run_worker,
        launcher=None,
        benchmark_runtime=None,
        env_runtime=None,
        recording_root=None,
        agent_runner=None,
    ):
        self._context = multiprocessing.get_context("spawn")
        self._worker = worker
        self._launcher = launcher
        self._benchmark_runtime = benchmark_runtime
        self._env_runtime = env_runtime
        self._recording_root = recording_root
        self._agent_runner = agent_runner
        self._idle_timeout = idle_timeout
        self._session: _Session | None = None
        self._releasing: Thread | None = None
        self._lock = Lock()
        self._changed = Condition(self._lock)
        self._dispatcher = Dispatcher(self._mark_exited)
        self._releasing_take: str | None = None
        self._closed = Event()
        self._reaper = Thread(target=self._reap_idle, name="live-simulation-reaper", daemon=True)
        self._reaper.start()

    def profiles(self, *, refresh: bool = False) -> list[dict]:
        benchmarks = self._benchmark_runtime.profiles() if self._benchmark_runtime is not None else []
        environments = []
        if self._env_runtime is not None:
            environments = (
                self._env_runtime.profiles(refresh=True) if refresh else self._env_runtime.profiles()
            )
        return [dict(profile) for profile in MANISKILL_PROFILES.values()] + benchmarks + environments

    def directory(self):
        from alpha_gym.dashboard.catalog import profiles

        from .replay_benchmarks import profiles as guided

        return [*profiles(), *MANISKILL_PROFILES.values(), *guided()]

    def _select_legacy(
        self,
        profile: str,
        *,
        control_mode: str | None,
        seed: int | None,
        task_id: str | None,
    ) -> tuple[dict, str, tuple, Callable | None, str | None]:
        settings = MANISKILL_PROFILES.get(profile) if isinstance(profile, str) else None
        benchmark = settings is None and isinstance(profile, str) and self._benchmark_runtime is not None
        if benchmark:
            profiles = self._benchmark_runtime.profiles()
            settings = next((entry for entry in profiles if entry["id"] == profile), None)
        if settings is None:
            raise LiveError(400, "Unknown simulation profile.")
        if control_mode is None:
            control_mode = "ee" if benchmark else "joint"
        if control_mode not in ("joint", "ee") or not settings[control_mode]:
            raise LiveError(400, "Control mode is unavailable for this simulation.")
        if seed is None:
            seed = 0 if benchmark else 42
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise LiveError(400, "The seed must be an integer from 0 to 4294967295.")
        tasks = settings["tasks"]
        if task_id is None and len(tasks) == 1:
            task_id = tasks[0]["id"]
        if (task_id is not None or tasks) and not any(t["id"] == task_id for t in tasks):
            raise LiveError(400, "Choose a task ID available in this environment.")
        launcher = self._benchmark_runtime.launch if benchmark else self._launcher
        args = (profile, seed, control_mode, task_id) if benchmark else (profile, seed, control_mode)
        return settings, control_mode, args, launcher, task_id

    def _configure_environment(self, settings, profile, task_id, options, *, take_id, preview):
        """Build a private worker configuration and a separate shareable task selection."""
        launch_config = self._env_runtime.validate(profile, task_id, {} if options is None else options)
        selections = dict(launch_config.get("options", {}))
        if launch_config.get("seed") is not None:
            selections["seed"] = launch_config["seed"]
        selected_task: dict = next((task for task in settings.get("tasks", ()) if task["id"] == task_id), {})
        launch_options = {
            name: selections[name]
            for field in selected_task.get("fields", ())
            if (name := field["name"]) in selections
        }
        if "case" in launch_config:
            launch_options = launch_config["selection"]

        config = {**launch_config, "require_binding": True, "viewer_enabled": take_id is None}
        if self._recording_root is not None:
            config.update(
                recording_root=str(self._recording_root),
                recording_identity=_recording_identity(settings, selected_task, task_id, selections, config),
            )
            if preview or take_id:
                config.update(initial_take_id=take_id, preview=preview)
        elif take_id is not None or preview:
            raise LiveError(503, "Interactive recording is unavailable.")
        return config, launch_options

    def create(
        self,
        profile: str,
        *,
        control_mode: str | None = None,
        seed: int | None = None,
        task_id: str | None = None,
        options: dict | None = None,
        record: bool = False,
        preview: bool = False,
    ) -> dict:
        if record and preview:
            raise LiveError(400, "Choose either task preview or immediate recording.")
        take_id = uuid4().hex if record else None
        launch_options = {}
        settings = None
        if self._env_runtime is not None and isinstance(profile, str):
            if profile.startswith(("playground.", "benchmark.")):
                settings = next(
                    (entry for entry in self._env_runtime.profiles() if entry["id"] == profile), None
                )
            elif hasattr(self._env_runtime, "selection"):
                settings = self._env_runtime.selection(profile)
        if settings is None:
            if record or preview:
                raise LiveError(400, "Choose a shared environment for interactive recording.")
            if options is not None:
                raise LiveError(400, "Launch options require a shared environment.")
            settings, control_mode, args, launcher, task_id = self._select_legacy(
                profile, control_mode=control_mode, seed=seed, task_id=task_id
            )
            launch_options = {"seed": args[1]}
        else:
            if control_mode is not None or seed is not None:
                raise LiveError(400, "Use the environment's launch options to set its control mode or seed.")
            if not isinstance(task_id, str) or not task_id:
                raise LiveError(400, "Choose a task ID available in this environment.")
            launch_config, launch_options = self._configure_environment(
                settings, profile, task_id, options, take_id=take_id, preview=preview
            )
            args = (profile, task_id, launch_config)
            launcher = self._env_runtime.launch
            control_mode = "native"

        with self._lock:
            if self._closed.is_set():
                raise LiveError(503, "The live simulation service is closed.")
            if self._releasing is not None and self._releasing.is_alive():
                raise LiveError(409, "The previous simulation is still releasing its episode.")
            if self._session is not None:
                raise LiveError(409, "Stop the current live simulation first.")
            parent, child = self._context.Pipe()
            worker_args = (child, *args)
            process = None
            try:
                if launcher is None:
                    process = self._context.Process(target=self._worker, args=worker_args, daemon=True)
                else:
                    process = launcher(self._worker, worker_args)
                process.start()
            except Exception as error:
                parent.close()
                if process is not None:
                    with suppress(OSError, AttributeError, ValueError):
                        process.close()
                if isinstance(error, LiveError):
                    raise
                log.exception("Could not launch live %s simulation in %s control mode", profile, control_mode)
                raise LiveError(503, "Could not launch the live simulation.") from error
            finally:
                child.close()
            self._session = _Session(
                uuid4().hex,
                profile,
                parent,
                process,
                AgentController(
                    self._changed, self._dispatcher.send, self._agent_runner, self._recording_root
                ),
                monotonic(),
                control_mode,
                config=settings,
                take_id=take_id,
                recording_available=self._recording_root is not None,
                compatibility=LegacyRecording(preview) if preview or record else None,
                task_id=task_id,
                launch_options=launch_options,
            )
            return self._session.status()

    def _get_session(self, session_id: str) -> _Session:
        session = self._session
        if session is None or session.id != session_id:
            raise LiveError(404, "Live simulation session not found.")
        session.last_request = monotonic()
        self._read_worker(session)
        return session

    def _read_worker(self, session):
        if session.connection_closed_at is None:
            try:
                for _ in range(32):
                    if not session.connection.poll():
                        break
                    self._receive_worker(session, session.connection.recv())
            except (EOFError, OSError):
                session.connection_closed_at = monotonic()
        exitcode = session.process.exitcode
        if exitcode is not None:
            self._mark_exited(session, exitcode)
        elif session.connection_closed_at is not None and session.state != "error":
            if monotonic() - session.connection_closed_at < _WORKER_EXIT_GRACE:
                # A worker often closes its pipe just before its exit status is observable.
                if session.state in {"ready", "ended"}:
                    session.state = "busy"
                return
            self._mark_exited(session, None)
        if session.state == "error" and session.agent.request is not None:
            session.agent.fail_request(session.error or "Simulator worker unavailable.")
        self._dispatcher.advance(session)

    def _receive_worker(self, session, receipt):
        state, frame, error, *metadata = receipt
        event = (metadata[2] or {}) if len(metadata) > 2 else {}
        if event.get("kind") != "refresh":
            session.state, session.error = state, error
        if metadata:
            session.task = metadata[0]
        receipt_metadata = metadata[1] if len(metadata) > 1 and metadata[1] else {}
        if receipt_metadata:
            if session.compatibility:
                session.compatibility.normalize_receipt(session.id, receipt_metadata)
            episode_changed = session.metadata.get("episodeId") != receipt_metadata.get("episodeId")
            if episode_changed or receipt_metadata.get("cameraError"):
                session.clear_frame()
            session.metadata = receipt_metadata
            if event.get("kind") != "refresh" and state in ("ready", "ended") and not session.recording:
                # A saved journal is read-only and cannot be bound to later movement.
                session.take_id = None
        frame_camera = event.get("frameCamera", receipt_metadata.get("frameCamera"))
        request = session.agent.request
        matches_request = request is not None and event.get("requestId") == request.id
        agent_image = matches_request and request.name == "observe"
        if (
            frame is not None
            and not agent_image
            and (frame_camera is None or frame_camera == session.metadata.get("camera"))
        ):
            session.frame = frame
            session.frame_version += 1
            session.frame_received_at = monotonic()
            session.frame_step = event.get("frameStep", receipt_metadata.get("frameStep"))
        if matches_request:
            session.agent.receive(session, frame, event)
        self._changed.notify_all()

    @staticmethod
    def _mark_exited(session: _Session, exitcode: int | None) -> None:
        if session.state == "error":
            return
        phase = " before the first camera frame" if session.frame_version == 0 else ""
        reason = f"exit status {exitcode}"
        if exitcode is None:
            reason = "worker connection closed"
        elif exitcode < 0:
            number = -exitcode
            reason = f"signal {number}"
            with suppress(ValueError):
                reason = f"{signal.Signals(number).name} ({reason})"
        session.state = "error"
        session.error = (
            f"The simulator process stopped{phase}: {reason}. Check the server terminal for details."
        )
        log.error("Live %s simulation stopped%s: %s", session.profile, phase, reason)

    def status(self, session_id: str) -> dict:
        with self._lock:
            return self._get_session(session_id).status()

    @property
    def releasing(self) -> bool:
        with self._lock:
            return self._releasing is not None and self._releasing.is_alive()

    def current(self) -> dict | None:
        """Reattach to the dashboard's single live session, if present."""
        with self._lock:
            if self._session is None:
                return None
            return self._get_session(self._session.id).status()

    def command(self, session_id: str, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise LiveError(400, "Expected a live command object.")
        with self._lock:
            session = self._get_session(session_id)
            self._dispatcher.dispatch(session, payload)
            return session.status()

    def agent_api(self, session_id, token, payload):
        with self._changed:
            session = self._session
            if session is None or session.id != session_id:
                raise LiveError(403, "This agent connection has expired.")
            return session.agent.api(session, token, payload)

    @staticmethod
    def _writing_take_id(session):
        if session.take_id is None or session.state == "error":
            return None
        recording = session.metadata.get("recording") or {}
        if recording.get("id") == session.take_id:
            return session.take_id if recording.get("state") == "recording" else None
        # The worker has not acknowledged creation of this new take yet.
        if session.state in {"starting", "busy"}:
            return session.take_id
        return None

    def frame(self, session_id: str, *, version: int | None = None) -> bytes | None:
        with self._lock:
            session = self._get_session(session_id)
            if version is not None and (session.frame is None or session.frame_version != version):
                raise LiveError(409, "The requested camera frame is no longer current.")
            return session.frame

    def delete(self, session_id: str) -> None:
        with self._lock:
            session = self._get_session(session_id)
            wait_for_release = self._stop(session)
        if wait_for_release is not None:
            wait_for_release.join()

    def _stop(self, session: _Session) -> Thread | None:
        session.agent.interrupt(session, state="idle", owner="manual", notify_worker=False)
        self._session = None
        remote = session.config is not None and session.config.get("remote")
        recording_worker = session.control_mode == "native" and self._recording_root is not None
        in_flight = session.state in {"starting", "busy"}
        if recording_worker:
            wait = not remote and not in_flight
            timeout = 5 if wait else 20
        else:
            wait = not (remote and in_flight)
            timeout = 10 if remote else 1
        if remote and not wait:
            timeout = REMOTE_DRAIN_TIMEOUT
        self._releasing_take = self._writing_take_id(session)
        self._releasing = Thread(
            target=self._release_worker,
            args=(session, timeout, recording_worker),
            name="live-worker-release",
            daemon=True,
        )
        self._releasing.start()
        return self._releasing if wait else None

    @staticmethod
    def _release_worker(session: _Session, timeout: float, drain: bool) -> None:
        # A stop signal also interrupts the worker's current agent operation at the tick boundary.
        with suppress(EOFError, OSError):
            session.connection.send(None)
        if drain:
            LiveManager._drain_shared(session, timeout)
        else:
            session.connection.close()
            LiveManager._finish_stop(session, timeout)

    @staticmethod
    def _drain_shared(session, timeout):
        deadline = monotonic() + timeout
        try:
            while session.process.is_alive() and monotonic() < deadline:
                if session.connection.poll(timeout=0.05):
                    session.connection.recv()
        except (EOFError, OSError):
            pass
        finally:
            session.connection.close()
            LiveManager._finish_stop(session, max(0, deadline - monotonic()))

    def active_take_ids(self):
        with self._lock:
            active = []
            if self._session is not None:
                self._read_worker(self._session)
                if (take_id := self._writing_take_id(self._session)) is not None:
                    active.append(take_id)
            if self._releasing_take and self._releasing is not None and self._releasing.is_alive():
                active.append(self._releasing_take)
            return active

    @staticmethod
    def _finish_stop(session: _Session, timeout: float) -> None:
        session.process.join(timeout=timeout)
        if session.process.is_alive():
            session.process.terminate()
            session.process.join(timeout=1)
        if session.process.is_alive():
            session.process.kill()
            session.process.join()
        session.process.close()

    def _reap_idle(self) -> None:
        while not self._closed.wait(timeout=min(self._idle_timeout, 0.03)):
            with self._lock:
                session = self._session
                if session is None:
                    continue
                self._read_worker(session)
                now = monotonic()
                active_agent = (
                    session.agent.run is not None
                    or session.agent.pending is not None
                    or session.agent.request is not None
                )
                if active_agent and now < session.agent.lease_until:
                    continue
                if now - session.last_request >= self._idle_timeout:
                    self._stop(session)

    def close(self) -> None:
        self._closed.set()
        with self._lock:
            if self._session is not None:
                self._stop(self._session)
            releasing = self._releasing
        self._reaper.join()
        if releasing is not None:
            releasing.join()
