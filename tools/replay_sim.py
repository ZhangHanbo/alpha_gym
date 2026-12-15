"""One isolated keyboard-driven simulator session for the local replay server."""

from __future__ import annotations

import base64
import hmac
import logging
import multiprocessing
import signal
from contextlib import suppress
from multiprocessing.connection import Connection
from secrets import token_urlsafe
from threading import Condition, Event, Lock, Thread
from time import monotonic
from uuid import uuid4

from tools.replay_agent import AgentRun, tool_list
from tools.replay_session import (
    _PROFILES,
    LiveError,
    _AgentRequest,
    _Session,
    _validate_command,
    _validate_env_command,
)

_CAMERA_ACTIONS = {"camera", "camera_view", "camera_retry"}
_AGENT_LEASE_TIMEOUT = 620.0
_WORKER_EXIT_GRACE = 0.15
# The remote worker can still be finishing a Reset, Render, or Close RPC.
_REMOTE_DRAIN_TIMEOUT = 365

log = logging.getLogger(__name__)


def _run_worker(connection: Connection, profile: str, seed: int, control_mode: str = "joint") -> None:
    from alpha_gym.simulations.maniskill_replay.worker import _run_worker as run_simulator

    run_simulator(connection, profile, seed, control_mode)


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
        return [dict(profile) for profile in _PROFILES.values()] + benchmarks + environments

    def _select_legacy(
        self,
        profile: str,
        *,
        control_mode: str | None,
        seed: int | None,
        task_id: str | None,
    ) -> tuple[dict, str, tuple, object, str | None]:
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
        launcher = self._benchmark_runtime.launch if benchmark else self._launcher
        args = (profile, seed, control_mode, task_id) if benchmark else (profile, seed, control_mode)
        return settings, control_mode, args, launcher, task_id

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
            launch_config = self._env_runtime.validate(profile, task_id, {} if options is None else options)
            selections = dict(launch_config.get("options", {}))
            if launch_config.get("seed") is not None:
                selections["seed"] = launch_config["seed"]
            selected_task = next((task for task in settings.get("tasks", ()) if task["id"] == task_id), {})
            launch_options = {
                name: selections[name]
                for field in selected_task.get("fields", ())
                if (name := field["name"]) in selections
            }
            if self._recording_root is not None:
                program_label = next(
                    (
                        choice["label"]
                        for field in selected_task.get("fields", ())
                        if field["name"] == "task_id"
                        for choice in field.get("choices", ())
                        if choice["id"] == selections.get("task_id")
                    ),
                    None,
                )
                launch_config = {
                    **launch_config,
                    "recording_root": str(self._recording_root),
                    "recording_identity": {
                        "envId": profile,
                        "taskId": task_id,
                        "envLabel": settings.get("label", profile),
                        "taskLabel": selected_task.get("label", task_id),
                        **({"programLabel": program_label} if program_label else {}),
                        "options": {
                            key: selections[key]
                            for key in (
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
                            if key in selections
                        },
                    },
                    "initial_take_id": take_id,
                    "preview": preview,
                }
            elif record or preview:
                raise LiveError(503, "Interactive recording is unavailable.")
            launch_config["require_binding"] = True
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
                monotonic(),
                control_mode,
                config=settings,
                take_id=take_id,
                preview_workspace=preview,
                recording_workspace=preview or record,
                task_id=task_id,
                launch_options=launch_options,
            )
            return self._status(self._session)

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
            self._fail_request(session, session.error or "Simulator worker unavailable.")
        self._advance(session)

    def _receive_worker(self, session, receipt):
        state, frame, error, *metadata = receipt
        event = (metadata[2] or {}) if len(metadata) > 2 else {}
        if event.get("kind") != "refresh":
            session.state, session.error = state, error
        if metadata:
            session.task = metadata[0]
        if len(metadata) > 1 and metadata[1]:
            session.metadata = metadata[1]
        receipt_metadata = metadata[1] if len(metadata) > 1 and metadata[1] else {}
        frame_camera = event.get("frameCamera", receipt_metadata.get("frameCamera"))
        request = session.agent.request
        matches_request = request is not None and event.get("requestId") == request.id
        agent_image = session.preview_workspace and matches_request and request.name == "observe"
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
            if event.get("kind") == "complete":
                request.result = event.get("result") or {}
                request.error = event.get("error")
                request.frame = frame
                request.done = True
                session.agent.request = None
                if request.name == "run_trajectory" and not session.agent.pending and not session.deferred:
                    self._accept_trajectory(session, request)
            elif event.get("kind") == "progress" and not request.cancelled:
                progress = event.get("result") or {}
                session.agent.result = progress
                session.agent.operation = progress.get("phase") or request.name
        self._changed.notify_all()

    def _accept_trajectory(self, session, request):
        agent = session.agent
        result = request.result
        agent.result = {
            key: result[key]
            for key in ("message", "measured", "observation", "steps", "status", "tracking")
            if key in result
        }
        agent.message = result.get("message") or request.error
        agent.resume_id = request.run_id if result.get("resumable") and self._recording(session) else None
        agent.can_replan = result.get("status") == "invalid" or (
            request.cancelled and not agent.resume_id and result.get("steps") == 0 and not request.resuming
        )
        if request.resuming and not request.cancelled:
            # Continuation is deterministic. No model was invoked to judge task completion.
            session.rotate_control()
            agent.state, agent.owner, agent.operation = "complete", "manual", None
            agent.completed = None
            self._take_event(
                session,
                {
                    "type": "agent_result",
                    "runId": request.run_id,
                    "status": result.get("status"),
                    "message": agent.message,
                    "completed": None,
                },
            )

    def _fail_request(self, session, message):
        request = session.agent.request
        request.error, request.done = message, True
        session.agent.request = None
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
            return self._status(self._get_session(session_id))

    @property
    def releasing(self) -> bool:
        with self._lock:
            return self._releasing is not None and self._releasing.is_alive()

    def current(self) -> dict | None:
        """Reattach to the dashboard's single live session, if present."""
        with self._lock:
            if self._session is None:
                return None
            return self._status(self._get_session(self._session.id))

    def _status(self, session):
        status = session.status()
        if session.control_mode == "native":
            status.update(controlToken=session.control_token, step=session.step)
            if session.take_id and "recording" not in status:
                status["recording"] = None
            if status.get("agentSkills"):
                error = getattr(self._agent_runner, "error", None)
                if self._agent_runner is None:
                    error = "The dashboard has no configured agent runner."
                status["agent"] = session.agent.describe(error)
        return status

    def command(self, session_id: str, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise LiveError(400, "Expected a live command object.")
        with self._lock:
            session = self._get_session(session_id)
            shared = session.control_mode == "native"
            action = payload.get("action")
            if not isinstance(action, str):
                raise LiveError(400, "Choose a live action.")
            if shared and action not in _CAMERA_ACTIONS and action != "record_begin":
                session.authorize(payload)
            if shared and action == "record_begin":
                self._begin_preview_recording(session, payload)
                return self._status(session)
            if shared and (action in _CAMERA_ACTIONS or action in ("record_start", "record_save", "reset")):
                self._session_command(session, payload)
                return self._status(session)
            if shared and action in ("agent_instruction", "agent_pause", "agent_takeover", "agent_resume"):
                self._agent_command(session, payload)
                return self._status(session)
            if shared and self._previewing(session):
                raise LiveError(409, "Start a take before moving the robot.")
            if session.state != "ready" and not (session.state == "ended" and action == "reset"):
                raise LiveError(409, "This live session cannot accept that command right now.")
            if shared:
                if session.agent.owner != "manual":
                    raise LiveError(409, "Take over to use manual controls.")
                command = _validate_env_command(payload, session.metadata)
                if action == "evaluate" and self._recording(session):
                    raise LiveError(409, "Save the take before checking the MobilePush goal.")
            else:
                command = _validate_command(
                    payload, session.profile, session.control_mode, config=session.config
                )
            self._send(session, command)
            return self._status(session)

    @staticmethod
    def _recording(session):
        return (session.metadata.get("recording") or {}).get("state") == "recording"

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

    @staticmethod
    def _previewing(session):
        return session.preview_workspace and session.metadata.get("preview", True)

    def _send(self, session, command):
        if session.control_mode == "native" and command["action"] in ("move", "native", "agent_skill"):
            command = {**command, "binding": session.motion_binding()}
        try:
            session.connection.send(command)
        except (EOFError, OSError):
            self._mark_exited(session, session.process.exitcode)
            if session.agent.request is not None:
                self._fail_request(session, session.error)
        else:
            session.state = "busy"

    def _session_command(self, session, payload):
        action = payload["action"]
        if session.state not in ("ready", "ended", "busy"):
            raise LiveError(409, "Wait for the simulator to finish starting.")
        if action in _CAMERA_ACTIONS:
            command = _validate_env_command(payload, session.metadata)
            if session.state == "busy":
                request = session.agent.request
                if (
                    session.preview_workspace
                    and request is not None
                    and request.name != "observe"
                    and not request.cancelled
                ):
                    with suppress(EOFError, OSError):
                        session.connection.send(command)
                else:
                    session.camera_command = command
            else:
                self._send(session, command)
            return
        if session.deferred is not None:
            raise LiveError(409, "A recording or episode change is already pending.")
        if action in ("record_start", "reset") and session.metadata.get("recovery") == "reconnect":
            raise LiveError(409, "Stop and reconnect to a fresh remote episode.")
        if action == "record_start":
            if session.preview_workspace:
                raise LiveError(409, "View the reset scene and start a take from that preview.")
            if self._recording_root is None:
                raise LiveError(503, "Interactive recording is unavailable.")
            if self._recording(session):
                raise LiveError(409, "Save this take before starting another.")
            session.recording_workspace = True
            session.take_id = uuid4().hex
            command = {"action": action, "takeId": session.take_id}
        elif action == "record_save":
            if not self._recording(session):
                raise LiveError(409, "There is no active take to save.")
            command = {"action": action, "reason": "saved"}
        else:
            command = {"action": "reset"}
        self._interrupt_agent(session, state="idle", owner="manual")
        session.agent.resume_id = None
        session.agent.can_replan = False
        if action != "record_save":
            session.agent.instruction = None
            session.agent.message = None
            session.agent.result = None
            session.agent.completed = None
        session.camera_command = None
        if session.state == "busy":
            session.deferred = command
        else:
            self._send(session, command)

    def _begin_preview_recording(self, session, payload):
        if not self._previewing(session) or session.state != "ready" or session.deferred is not None:
            raise LiveError(409, "View the task before starting a take.")
        version = payload.get("frameVersion")
        if type(version) is not int or version < 1:
            raise LiveError(400, "Provide the displayed preview frame version.")
        if (
            not session.metadata.get("previewReady")
            or session.frame is None
            or session.frame_step != 0
            or version != session.frame_version
        ):
            raise LiveError(409, "Wait for the current task image before starting a take.")
        instruction = None
        if "instruction" in payload:
            self._require_agent(session)
            instruction = self._validate_instruction(payload["instruction"])
        session.take_id = uuid4().hex
        session.rotate_control()
        self._send(session, {"action": "record_begin", "takeId": session.take_id})
        if instruction is not None and session.state == "busy":
            self._queue_agent(session, instruction, previous=None)

    def _take_event(self, session, event):
        if self._recording_root is None or not session.take_id:
            return
        from tools.replay_take import append_take_event

        try:
            step = (session.metadata.get("recording") or {}).get("steps", 0)
            append_take_event(self._recording_root, session.take_id, {"step": step, **event})
        except (OSError, ValueError):
            log.exception("Could not append agent activity to the interactive take")

    def _interrupt_agent(self, session, *, state, owner, notify_worker=True):
        session.rotate_control()
        agent = session.agent
        agent.pending = None
        agent.handoff = None
        if agent.run is not None:
            agent.run.cancelled.set()
            agent.run = None
        if agent.request is not None:
            agent.after_pause = state, owner
            agent.state = "pausing"
            if not agent.request.cancelled:
                agent.request.cancelled = True
                if notify_worker and agent.request.name != "observe":
                    with suppress(EOFError, OSError):
                        session.connection.send({"action": "cancel_agent", "requestId": agent.request.id})
        else:
            agent.state, agent.owner = state, owner
            agent.operation = None
        self._changed.notify_all()

    def _agent_command(self, session, payload):
        action = payload["action"]
        agent = session.agent
        if not session.metadata.get("agentSkills"):
            raise LiveError(409, "Agent control is unavailable for this preset.")
        if self._previewing(session):
            raise LiveError(409, "Start a take from the displayed preview.")
        if action in ("agent_pause", "agent_takeover"):
            if agent.owner != "agent" or session.deferred is not None:
                raise LiveError(409, "There is no active agent control to interrupt.")
            owner = "agent" if action == "agent_pause" else "manual"
            self._interrupt_agent(session, state="paused", owner=owner)
            if agent.request is not None:
                agent.handoff = action
            else:
                self._take_event(session, {"type": "handoff", "action": action, "owner": owner})
            return
        if not self._recording(session) or session.deferred is not None:
            raise LiveError(409, "Start recording before sending an agent instruction.")
        if session.state not in ("ready", "busy"):
            raise LiveError(409, "Reset the simulator before sending another instruction.")
        if action == "agent_resume":
            if agent.state != "paused" or session.state != "ready":
                raise LiveError(409, "Wait for the paused operation to settle before resuming.")
            if agent.resume_id is not None:
                self._resume_trajectory(session)
                return
            if not agent.can_replan:
                raise LiveError(409, "There are no remaining targets. Send a new instruction.")
        self._require_agent(session)
        instruction = self._validate_instruction(
            agent.instruction if action == "agent_resume" else payload.get("instruction")
        )
        previous = agent.instruction if action != "agent_resume" else None
        self._queue_agent(session, instruction, previous)
        self._advance(session)

    def _resume_trajectory(self, session):
        agent = session.agent
        session.rotate_control()
        request = _AgentRequest(uuid4().hex, "run_trajectory", run_id=agent.resume_id, resuming=True)
        agent.request = request
        agent.state, agent.owner, agent.operation = "running", "agent", request.name
        agent.lease_until = monotonic() + _AGENT_LEASE_TIMEOUT
        self._take_event(
            session, {"type": "handoff", "action": "agent_resume", "owner": "agent", "runId": request.run_id}
        )
        self._send(
            session,
            {
                "action": "agent_skill",
                "requestId": request.id,
                "runId": request.run_id,
                "skill": request.name,
                "resume": True,
            },
        )

    def _require_agent(self, session):
        if not session.metadata.get("agentSkills"):
            raise LiveError(409, "Agent control is unavailable for this preset.")
        if self._agent_runner is None or getattr(self._agent_runner, "error", None):
            raise LiveError(503, self._status(session)["agent"]["error"])

    @staticmethod
    def _validate_instruction(instruction):
        if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 3000:
            raise LiveError(400, "Enter an instruction of 1 to 3,000 characters.")
        return instruction.strip()

    def _queue_agent(self, session, instruction, previous):
        self._interrupt_agent(session, state="running", owner="agent")
        agent = session.agent
        agent.resume_id = None
        agent.can_replan = True
        agent.pending = instruction, previous
        agent.instruction, agent.message, agent.result = instruction, None, None
        agent.completed = None
        agent.owner = "agent"
        agent.lease_until = monotonic() + _AGENT_LEASE_TIMEOUT

    def _advance(self, session):
        agent = session.agent
        if agent.after_pause is not None and agent.request is None:
            agent.state, agent.owner = agent.after_pause
            agent.after_pause = None
            agent.operation = None
            if agent.handoff is not None:
                self._take_event(session, {"type": "handoff", "action": agent.handoff, "owner": agent.owner})
                agent.handoff = None
        if session.state == "error":
            if agent.run is not None or agent.pending is not None:
                self._interrupt_agent(session, state="error", owner="manual")
                agent.message = session.error
            return
        if session.state not in ("ready", "ended"):
            return
        if session.deferred is not None:
            command, session.deferred = session.deferred, None
            self._send(session, command)
            return
        if session.camera_command is not None:
            command, session.camera_command = session.camera_command, None
            self._send(session, command)
            return
        if agent.pending is not None:
            (instruction, previous), agent.pending = agent.pending, None
            if session.state != "ready" or not self._recording(session):
                agent.state, agent.owner = "paused", "manual"
                agent.message = (
                    "The preview could not start a take. Check the camera and try again."
                    if self._previewing(session)
                    else "The episode ended before the instruction could start."
                )
                return
            run = AgentRun(
                uuid4().hex, token_urlsafe(32), instruction, tuple(session.metadata["agentSkills"]), previous
            )
            agent.run, agent.state, agent.owner = run, "running", "agent"
            self._take_event(
                session,
                {
                    "type": "instruction",
                    "runId": run.id,
                    "instruction": instruction,
                    "model": getattr(self._agent_runner, "model", None),
                    "effort": getattr(self._agent_runner, "effort", None),
                },
            )
            Thread(target=self._run_agent, args=(session, run), daemon=True).start()

    def _run_agent(self, session, run):
        try:
            message, error = self._agent_runner(session.id, run)
        except Exception:
            log.exception("The interactive recording agent failed")
            message, error = None, "Could not launch the Codex agent. Check the dashboard logs."
        with self._lock:
            if self._session is not session or session.agent.run is not run:
                return
            if session.agent.request is not None:
                self._interrupt_agent(session, state="error", owner="manual")
                session.agent.message = error or "The agent disconnected during a simulator operation."
            else:
                self._finish_agent(
                    session,
                    run,
                    "error" if error else "complete",
                    error or message or "The agent finished without reporting the instruction outcome.",
                )

    def _finish_agent(self, session, run, state, message, completed=None):
        session.rotate_control()
        agent = session.agent
        agent.run = None
        agent.state, agent.owner, agent.operation = state, "manual", None
        agent.message = message
        agent.completed = completed
        agent.can_replan = False
        agent.resume_id = None
        self._take_event(
            session,
            {
                "type": "agent_result",
                "runId": run.id,
                "status": state,
                "message": message,
                "completed": completed,
            },
        )

    def agent_api(self, session_id, token, payload):
        with self._changed:
            session = self._session
            if session is None or session.id != session_id or session.agent.run is None:
                raise LiveError(403, "This agent connection has expired.")
            run = session.agent.run
            if not hmac.compare_digest(token.encode(), ("Bearer " + run.token).encode()):
                raise LiveError(403, "This agent connection has expired.")
            session.last_request = monotonic()
            if payload["action"] == "list":
                return {"tools": tool_list(run.skills)}
            if payload["action"] != "tool":
                raise LiveError(400, "Unknown agent request.")
            name, arguments = payload.get("name"), payload.get("arguments")
            if not isinstance(arguments, dict):
                raise LiveError(400, "Expected agent tool arguments.")
            if name == "finish":
                message, completed = arguments.get("message"), arguments.get("completed")
                valid_message = isinstance(message, str) and 1 <= len(message.strip()) <= 600
                if not valid_message or type(completed) is not bool:
                    raise LiveError(400, "Report a completion flag and a short instruction result.")
                if session.agent.request is not None:
                    raise LiveError(409, "Wait for the current simulator operation before finishing.")
                self._finish_agent(session, run, "complete", message, completed)
                return {"reported": True}
            observing = name == "observe"
            if not observing and name not in run.skills:
                raise LiveError(400, "This operation is unavailable for the selected preset.")
            deadline = monotonic() + _REMOTE_DRAIN_TIMEOUT
            while session.state == "busy" and session.agent.run is run:
                if monotonic() >= deadline:
                    raise LiveError(409, "The simulator is still busy.")
                self._changed.wait(timeout=0.25)
            if session.agent.run is not run or self._session is not session:
                raise LiveError(409, "The operator interrupted this instruction.")
            if session.state != "ready" and not (observing and session.state == "ended"):
                raise LiveError(409, "The episode has ended or is unavailable.")
            if not observing:
                if not self._recording(session):
                    raise LiveError(409, "This take is closed.")
                if not run.observed:
                    raise LiveError(409, "Observe the current state before submitting a trajectory.")
                if run.trajectory_submitted:
                    raise LiveError(409, "This instruction already submitted its trajectory.")
                run.trajectory_submitted = True
            request = _AgentRequest(uuid4().hex, name, run_id=run.id)
            session.agent.request = request
            session.agent.operation = name
            command = (
                {"action": "agent_observe", "camera": arguments.get("camera")}
                if observing
                else {"action": "agent_skill", "skill": name, "arguments": arguments, "runId": run.id}
            )
            self._send(session, {**command, "requestId": request.id})
            while not request.done and session.agent.run is run and self._session is session:
                self._changed.wait(timeout=0.25)
            if session.agent.run is not run or self._session is not session:
                raise LiveError(409, "The operator interrupted this instruction.")
            session.agent.operation = None
            if request.error:
                session.agent.message = request.error
                raise LiveError(409, request.error)
            result = request.result or {}
            if observing:
                run.observed = True
                if result.get("privilegedSimulation"):
                    self._take_event(
                        session,
                        {
                            "type": "agent_observation",
                            "runId": run.id,
                            "privilegedGeometry": True,
                        },
                    )
                if request.frame is not None:
                    result = {**result, "jpeg": base64.b64encode(request.frame).decode("ascii")}
            else:
                if result.get("status") == "invalid":
                    run.trajectory_submitted = False
            return result

    def frame(self, session_id: str, *, version: int | None = None) -> bytes | None:
        with self._lock:
            session = self._get_session(session_id)
            if version is not None and session.frame_version != version:
                raise LiveError(409, "The requested camera frame is no longer current.")
            return session.frame

    def delete(self, session_id: str) -> None:
        with self._lock:
            session = self._get_session(session_id)
            wait_for_release = self._stop(session)
        if wait_for_release is not None:
            wait_for_release.join()

    def _stop(self, session: _Session) -> Thread | None:
        self._interrupt_agent(session, state="idle", owner="manual", notify_worker=False)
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
            timeout = _REMOTE_DRAIN_TIMEOUT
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
