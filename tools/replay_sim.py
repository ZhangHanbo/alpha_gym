"""One isolated keyboard-driven simulator session for the local replay server."""

from __future__ import annotations

import logging
import multiprocessing
import signal
from contextlib import suppress
from dataclasses import dataclass
from multiprocessing.connection import Connection
from threading import Event, Lock, Thread
from time import monotonic
from uuid import uuid4

_PROFILES = {
    "tabletop": {
        "id": "tabletop",
        "label": "Franka tabletop",
        "robot": {"id": "panda", "label": "Franka Panda"},
        "base": False,
        "ee": True,
        "joint": True,
        "tasks": [{"id": "PickCube-v1", "label": "Pick and place the cube"}],
    },
    "uplook": {
        "id": "uplook",
        "label": "Franka Uplook",
        "robot": {"id": "panda", "label": "Franka Panda"},
        "base": False,
        "ee": True,
        "joint": True,
        "tasks": [],
    },
    "fetch": {
        "id": "fetch",
        "label": "Fetch ReplicaCAD",
        "robot": {"id": "fetch", "label": "Fetch"},
        "base": True,
        "ee": True,
        "joint": True,
        "tasks": [],
    },
}

_BASE_MOTIONS = ("forward", "back", "left", "right")

log = logging.getLogger(__name__)


class LiveError(Exception):
    """A request error the loopback server can present to its client."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _is_direction(value, *, allow_zero: bool = False) -> bool:
    return type(value) is int and (value in (-1, 1) or (allow_zero and value == 0))


def _validate_move(payload: dict, config: dict, control_mode: str) -> dict:
    forward, turn = payload.get("forward", 0), payload.get("turn", 0)
    if not (_is_direction(forward, allow_zero=True) and _is_direction(turn, allow_zero=True)):
        raise LiveError(400, "Base directions must be -1, 0 or 1.")
    if (forward or turn) and not config["base"]:
        raise LiveError(400, "This simulation has no movable base.")

    command = {"action": "move", "forward": forward, "turn": turn}
    if "ee" in payload:
        vector = payload["ee"]
        if (
            control_mode != "ee"
            or not isinstance(vector, list)
            or len(vector) != 3
            or not all(_is_direction(value, allow_zero=True) for value in vector)
        ):
            raise LiveError(400, "Provide three signed axes in end-effector mode.")
        if any(vector):
            command["ee"] = list(vector)
    if "joint" in payload or "direction" in payload:
        joint, direction = payload.get("joint"), payload.get("direction")
        if (
            control_mode != "joint"
            or type(joint) is not int
            or not 1 <= joint <= 7
            or not _is_direction(direction)
        ):
            raise LiveError(400, "Provide a joint from 1 to 7 and a direction in joint mode.")
        command.update(joint=joint, direction=direction)
    if "gripper" in payload:
        if not isinstance(payload["gripper"], bool):
            raise LiveError(400, "The gripper state must be a boolean.")
        command["gripper"] = payload["gripper"]
    if not (forward or turn or any(part in command for part in ("joint", "ee", "gripper"))):
        raise LiveError(400, "Provide a movement or gripper command.")
    return command


def _validate_command(payload, profile: str, control_mode: str, *, config: dict | None = None) -> dict:
    if not isinstance(payload, dict):
        raise LiveError(400, "Expected a live command object.")

    action = payload.get("action")
    if action == "reset":
        return {"action": action}
    if config is None:
        config = _PROFILES[profile]
    arm = {}
    if "arm" in payload:
        if payload["arm"] not in config.get("arms", ()):
            raise LiveError(400, "Choose an available robot arm.")
        arm["arm"] = payload["arm"]
    if action == "move":
        return _validate_move(payload, config, control_mode) | arm
    direction = payload.get("direction")
    valid_direction = _is_direction(direction)
    if action == "joint" and control_mode == "joint":
        joint = payload.get("joint")
        if type(joint) is int and 1 <= joint <= 7 and valid_direction:
            return {"action": action, "joint": joint, "direction": direction}
    if action == "ee" and control_mode == "ee":
        axis = payload.get("axis")
        if axis in ("x", "y", "z") and valid_direction:
            return {"action": action, "axis": axis, "direction": direction, **arm}
    if action == "gripper":
        is_open = payload.get("open")
        if isinstance(is_open, bool):
            return {"action": action, "open": is_open, **arm}
    if action == "base" and config["base"]:
        motion = payload.get("motion")
        if isinstance(motion, str) and motion in _BASE_MOTIONS:
            return {"action": action, "motion": motion}
    raise LiveError(400, "Invalid command for this simulation.")


def _run_worker(
    connection: Connection, profile: str, seed: int, control_mode: str = "joint", *, legacy: bool = False
) -> None:
    from alpha_gym.simulations.maniskill_replay.worker import _run_worker as run_simulator

    run_simulator(connection, profile, seed, control_mode, legacy=legacy)


@dataclass
class _Session:
    id: str
    profile: str
    connection: Connection
    process: multiprocessing.Process
    last_request: float
    control_mode: str = "joint"
    state: str = "starting"
    frame: bytes | None = None
    frame_version: int = 0
    error: str | None = None
    config: dict | None = None
    task: dict | None = None

    def status(self) -> dict:
        status = {"id": self.id, "state": self.state, "frameVersion": self.frame_version, "error": self.error}
        if self.task is not None:
            status["task"] = self.task
        return status


class LiveManager:
    """Serialize requests to one spawned worker and reap it after inactivity."""

    def __init__(
        self,
        *,
        idle_timeout: float = 30,
        worker=_run_worker,
        launcher=None,
        benchmark_runtime=None,
    ):
        self._context = multiprocessing.get_context("spawn")
        self._worker = worker
        self._launcher = launcher
        self._benchmark_runtime = benchmark_runtime
        self._idle_timeout = idle_timeout
        self._session: _Session | None = None
        self._lock = Lock()
        self._closed = Event()
        self._reaper = Thread(target=self._reap_idle, name="live-simulation-reaper", daemon=True)
        self._reaper.start()

    def profiles(self) -> list[dict]:
        benchmarks = self._benchmark_runtime.profiles() if self._benchmark_runtime is not None else []
        return [dict(profile) for profile in _PROFILES.values()] + benchmarks

    def create(
        self,
        profile: str,
        *,
        control_mode: str | None = None,
        seed: int | None = None,
        task_id: str | None = None,
    ) -> dict:
        settings = _PROFILES.get(profile) if isinstance(profile, str) else None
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

        with self._lock:
            if self._closed.is_set():
                raise LiveError(503, "The live simulation service is closed.")
            if self._session is not None:
                raise LiveError(409, "Stop the current live simulation first.")
            parent, child = self._context.Pipe()
            worker_args = (child, profile, seed, control_mode)
            launcher = self._launcher
            if benchmark:
                launcher = self._benchmark_runtime.launch
                worker_args += (task_id,)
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
                monotonic(),
                control_mode,
                config=settings,
            )
            return self._session.status()

    def _get_session(self, session_id: str) -> _Session:
        session = self._session
        if session is None or session.id != session_id:
            raise LiveError(404, "Live simulation session not found.")
        session.last_request = monotonic()
        # Once the worker has exited, any final message is already in the pipe.
        # A pipe EOF can precede the process status, so wait for the next poll.
        exitcode = session.process.exitcode
        try:
            if session.connection.poll():
                session.state, frame, session.error, *metadata = session.connection.recv()
                if metadata:
                    session.task = metadata[0]
                if frame is not None:
                    session.frame = frame
                    session.frame_version += 1
        except (EOFError, OSError):
            pass
        if exitcode is not None:
            self._mark_exited(session, exitcode)
        return session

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

    def command(self, session_id: str, payload: dict) -> dict:
        with self._lock:
            session = self._get_session(session_id)
            command = _validate_command(payload, session.profile, session.control_mode, config=session.config)
            if session.state != "ready" and not (session.state == "ended" and command["action"] == "reset"):
                raise LiveError(409, "This live session cannot accept that command right now.")
            try:
                session.connection.send(command)
            except (EOFError, OSError):
                self._mark_exited(session, session.process.exitcode)
            else:
                session.state = "busy"
            return session.status()

    def frame(self, session_id: str) -> bytes | None:
        with self._lock:
            return self._get_session(session_id).frame

    def delete(self, session_id: str) -> None:
        with self._lock:
            session = self._get_session(session_id)
            self._stop(session)

    def _stop(self, session: _Session) -> None:
        self._session = None
        with suppress(OSError):
            session.connection.send(None)
        session.connection.close()
        session.process.join(timeout=1)
        if session.process.is_alive():
            session.process.terminate()
            session.process.join(timeout=1)
        if session.process.is_alive():
            session.process.kill()
            session.process.join()
        session.process.close()

    def _reap_idle(self) -> None:
        while not self._closed.wait(timeout=min(self._idle_timeout, 1)):
            with self._lock:
                session = self._session
                if session is not None and monotonic() - session.last_request >= self._idle_timeout:
                    self._stop(session)

    def close(self) -> None:
        self._closed.set()
        with self._lock:
            if self._session is not None:
                self._stop(self._session)
        self._reaper.join()
