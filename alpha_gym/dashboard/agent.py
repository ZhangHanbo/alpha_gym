"""Session-bound agent execution, progress, cancellation, and manual handoff."""

from __future__ import annotations

import base64
import hmac
import logging
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from secrets import token_urlsafe
from threading import Condition, Thread
from time import monotonic
from typing import Any
from uuid import uuid4

from .dispatcher import REMOTE_DRAIN_TIMEOUT, LiveError
from .replay_agent import AgentRun, tool_list

_AGENT_LEASE_TIMEOUT = 620.0
log = logging.getLogger(__name__)


@dataclass
class _AgentRequest:
    id: str
    name: str
    result: dict | None = None
    error: str | None = None
    frame: bytes | None = None
    done: bool = False
    cancelled: bool = False
    run_id: str | None = None
    resuming: bool = False


@dataclass
class AgentController:
    """One session's revocable agent lease, request and trajectory continuation."""

    _changed: Condition
    _send: Callable
    _agent_runner: Any
    _recording_root: Any
    run: AgentRun | None = None
    request: _AgentRequest | None = None
    pending: tuple[str, str | None] | None = None
    after_pause: tuple[str, str] | None = None
    handoff: str | None = None
    state: str = "idle"
    owner: str = "manual"
    instruction: str | None = None
    operation: str | None = None
    message: str | None = None
    result: dict | None = None
    completed: bool | None = None
    lease_until: float = 0.0
    resume_id: str | None = None
    can_replan: bool = False

    @property
    def error(self):
        if self._agent_runner is None:
            return "The dashboard has no configured agent runner."
        return getattr(self._agent_runner, "error", None)

    def describe(self):
        error = self.error
        return {
            "state": self.state,
            "owner": self.owner,
            "canResume": self.state == "paused" and (self.resume_id is not None or self.can_replan),
            "instruction": self.instruction,
            "operation": self.operation,
            "message": self.message,
            "result": self.result,
            "completed": self.completed,
            "available": error is None,
            "error": error,
        }

    def receive(self, session, frame, event):
        request = self.request
        if request is None or event.get("requestId") != request.id:
            return
        if event.get("kind") == "complete":
            request.result = event.get("result") or {}
            request.error = event.get("error")
            request.frame = frame
            request.done = True
            self.request = None
            if request.name == "run_trajectory" and not self.pending and not session.deferred:
                self._accept_trajectory(session, request)
        elif event.get("kind") == "progress" and not request.cancelled:
            progress = event.get("result") or {}
            self.result = progress
            self.operation = progress.get("phase") or request.name

    def _accept_trajectory(self, session, request):
        result = request.result
        self.result = {
            key: result[key]
            for key in ("message", "measured", "observation", "steps", "status", "tracking")
            if key in result
        }
        self.message = result.get("message") or request.error
        self.resume_id = request.run_id if result.get("resumable") and session.recording else None
        self.can_replan = result.get("status") == "invalid" or (
            request.cancelled and not self.resume_id and result.get("steps") == 0 and not request.resuming
        )
        if request.resuming and not request.cancelled:
            # Continuation is deterministic. No model was invoked to judge task completion.
            session.rotate_control()
            self.state, self.owner, self.operation = "complete", "manual", None
            self.completed = None
            self._take_event(
                session,
                {
                    "type": "agent_result",
                    "runId": request.run_id,
                    "status": result.get("status"),
                    "message": self.message,
                    "completed": None,
                },
            )

    def fail_request(self, message):
        request = self.request
        if request is None:
            return
        request.error, request.done = message, True
        self.request = None
        self._changed.notify_all()

    def _take_event(self, session, event):
        if self._recording_root is None or not session.recording:
            return
        from .replay_take import append_take_event

        try:
            step = (session.metadata.get("recording") or {}).get("steps", 0)
            append_take_event(self._recording_root, session.take_id, {"step": step, **event})
        except (OSError, ValueError):
            log.exception("Could not append agent activity to the interactive take")

    def interrupt(self, session, *, state, owner, notify_worker=True):
        session.rotate_control()
        self.pending = None
        self.handoff = None
        if self.run is not None:
            self.run.cancelled.set()
            self.run = None
        if self.request is not None:
            self.after_pause = state, owner
            self.state = "pausing"
            if not self.request.cancelled:
                self.request.cancelled = True
                if notify_worker and self.request.name != "observe":
                    with suppress(EOFError, OSError):
                        session.connection.send({"action": "cancel_agent", "requestId": self.request.id})
        else:
            self.state, self.owner = state, owner
            self.operation = None
        self._changed.notify_all()

    def release(self, session, *, clear_instruction=True):
        """Revoke all control for the old episode or take."""
        self.interrupt(session, state="idle", owner="manual")
        self.resume_id = None
        self.can_replan = False
        if clear_instruction:
            self.instruction = self.message = self.result = self.completed = None

    def command(self, session, payload):
        action = payload["action"]
        if not session.metadata.get("agentSkills"):
            raise LiveError(409, "Agent control is unavailable for this preset.")
        if action in ("agent_pause", "agent_takeover"):
            if self.owner != "agent" or session.deferred is not None:
                raise LiveError(409, "There is no active agent control to interrupt.")
            owner = "agent" if action == "agent_pause" else "manual"
            self.interrupt(session, state="paused", owner=owner)
            if self.request is not None:
                self.handoff = action
            else:
                self._take_event(session, {"type": "handoff", "action": action, "owner": owner})
            return
        if not session.recording or session.deferred is not None:
            raise LiveError(409, "Start recording before sending an agent instruction.")
        if session.state not in ("ready", "busy"):
            raise LiveError(409, "Reset the simulator before sending another instruction.")
        if action == "agent_resume":
            if self.state != "paused" or session.state != "ready":
                raise LiveError(409, "Wait for the paused operation to settle before resuming.")
            if self.resume_id is not None:
                self._resume_trajectory(session)
                return
            if not self.can_replan:
                raise LiveError(409, "There are no remaining targets. Send a new instruction.")
        self.require(session)
        instruction = self.validate_instruction(
            self.instruction if action == "agent_resume" else payload.get("instruction")
        )
        previous = self.instruction if action != "agent_resume" else None
        self.queue(session, instruction, previous)

    def _resume_trajectory(self, session):
        session.rotate_control()
        request = _AgentRequest(uuid4().hex, "run_trajectory", run_id=self.resume_id, resuming=True)
        self.request = request
        self.state, self.owner, self.operation = "running", "agent", request.name
        self.lease_until = monotonic() + _AGENT_LEASE_TIMEOUT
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

    def require(self, session):
        if not session.metadata.get("agentSkills"):
            raise LiveError(409, "Agent control is unavailable for this preset.")
        if self.error:
            raise LiveError(503, self.error)

    @staticmethod
    def validate_instruction(instruction):
        if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 3000:
            raise LiveError(400, "Enter an instruction of 1 to 3,000 characters.")
        return instruction.strip()

    def queue(self, session, instruction, previous):
        self.interrupt(session, state="running", owner="agent")
        self.resume_id = None
        self.can_replan = True
        self.pending = instruction, previous
        self.instruction, self.message, self.result = instruction, None, None
        self.completed = None
        self.owner = "agent"
        self.lease_until = monotonic() + _AGENT_LEASE_TIMEOUT

    def settle(self, session):
        if self.after_pause is not None and self.request is None:
            self.state, self.owner = self.after_pause
            self.after_pause = None
            self.operation = None
            if self.handoff is not None:
                self._take_event(session, {"type": "handoff", "action": self.handoff, "owner": self.owner})
                self.handoff = None
        if session.state == "error" and (self.run is not None or self.pending is not None):
            self.interrupt(session, state="error", owner="manual")
            self.message = session.error

    def start_pending(self, session):
        """Run only after the worker has acknowledged the exact requested take."""
        if self.pending is not None:
            (instruction, previous), self.pending = self.pending, None
            if session.state != "ready" or not session.recording:
                self.state, self.owner = "paused", "manual"
                self.message = "The recording is unavailable. Check the camera and try again."
                return
            run = AgentRun(
                uuid4().hex, token_urlsafe(32), instruction, tuple(session.metadata["agentSkills"]), previous
            )
            self.run, self.state, self.owner = run, "running", "agent"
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
        with self._changed:
            if self.run is not run:
                return
            if self.request is not None:
                self.interrupt(session, state="error", owner="manual")
                self.message = error or "The agent disconnected during a simulator operation."
            else:
                self._finish_agent(
                    session,
                    run,
                    "error" if error else "complete",
                    error or message or "The agent finished without reporting the instruction outcome.",
                )

    def _finish_agent(self, session, run, state, message, completed=None):
        session.rotate_control()
        self.run = None
        self.state, self.owner, self.operation = state, "manual", None
        self.message = message
        self.completed = completed
        self.can_replan = False
        self.resume_id = None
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

    def api(self, session, token, payload):
        """Serve one authenticated MCP request while holding the manager's condition."""
        if self.run is None:
            raise LiveError(403, "This agent connection has expired.")
        run = self.run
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
            if self.request is not None:
                raise LiveError(409, "Wait for the current simulator operation before finishing.")
            self._finish_agent(session, run, "complete", message, completed)
            return {"reported": True}
        observing = name == "observe"
        if not observing and name not in run.skills:
            raise LiveError(400, "This operation is unavailable for the selected preset.")
        deadline = monotonic() + REMOTE_DRAIN_TIMEOUT
        while session.state == "busy" and self.run is run:
            if monotonic() >= deadline:
                raise LiveError(409, "The simulator is still busy.")
            self._changed.wait(timeout=0.25)
        if self.run is not run:
            raise LiveError(409, "The operator interrupted this instruction.")
        if session.state != "ready" and not (observing and session.state == "ended"):
            raise LiveError(409, "The episode has ended or is unavailable.")
        if not observing:
            if not session.recording:
                raise LiveError(409, "This take is closed.")
            if not run.observed:
                raise LiveError(409, "Observe the current state before submitting a trajectory.")
            if run.trajectory_submitted:
                raise LiveError(409, "This instruction already submitted its trajectory.")
            run.trajectory_submitted = True
        request = _AgentRequest(uuid4().hex, name, run_id=run.id)
        self.request = request
        self.operation = name
        command = (
            {"action": "agent_observe", "camera": arguments.get("camera")}
            if observing
            else {"action": "agent_skill", "skill": name, "arguments": arguments, "runId": run.id}
        )
        self._send(session, {**command, "requestId": request.id})
        while not request.done and self.run is run:
            self._changed.wait(timeout=0.25)
        if self.run is not run:
            raise LiveError(409, "The operator interrupted this instruction.")
        self.operation = None
        if request.error:
            self.message = request.error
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
        elif result.get("status") == "invalid":
            run.trajectory_submitted = False
        return result
