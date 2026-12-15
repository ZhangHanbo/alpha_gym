"""Validate live commands, bind them to the observed state, and serialize worker writes."""

from __future__ import annotations

from math import isfinite, prod
from uuid import uuid4

from .legacy import MANISKILL_PROFILES, LegacyRecording

# The remote worker can still be finishing a Reset, Render, or Close RPC.
REMOTE_DRAIN_TIMEOUT = 365
_CAMERA_ACTIONS = {"camera", "camera_view", "camera_retry"}
_AGENT_ACTIONS = {"agent_instruction", "agent_pause", "agent_takeover", "agent_resume"}

_BASE_MOTIONS = ("forward", "back", "left", "right")


class LiveError(Exception):
    """A request error the loopback server can present to its client."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _is_direction(value, *, allow_zero: bool = False) -> bool:
    return type(value) is int and (value in (-1, 1) or (allow_zero and value == 0))


def _validate_move(payload: dict, config: dict, control_mode: str) -> dict:
    forward, turn = payload.get("forward", 0), payload.get("turn", 0)
    strafe = payload.get("strafe", 0)
    if not all(_is_direction(direction, allow_zero=True) for direction in (forward, turn, strafe)):
        raise LiveError(400, "Base directions must be -1, 0 or 1.")
    if (forward or turn) and not config["base"]:
        raise LiveError(400, "This simulation has no movable base.")
    if strafe and not config.get("strafe"):
        raise LiveError(400, "This base cannot strafe.")

    command = {"action": "move", "forward": forward, "turn": turn}
    if strafe:
        command["strafe"] = strafe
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
        joints = config.get("joints")
        valid_joint = (type(joint) is int and 1 <= joint <= 7) if joints is None else joint in joints
        if control_mode != "joint" or not valid_joint or not _is_direction(direction):
            raise LiveError(400, "Provide an available joint and a direction in joint mode.")
        command.update(joint=joint, direction=direction)
    if "gripper" in payload:
        if not isinstance(payload["gripper"], bool) or not config.get("gripper", True):
            raise LiveError(400, "Provide an available gripper's open or closed state.")
        command["gripper"] = payload["gripper"]
    if not (forward or turn or strafe or any(part in command for part in ("joint", "ee", "gripper"))):
        raise LiveError(400, "Provide a movement or gripper command.")
    return command


def _validate_command(payload, profile: str, control_mode: str, *, config: dict | None = None) -> dict:
    if not isinstance(payload, dict):
        raise LiveError(400, "Expected a live command object.")

    action = payload.get("action")
    if action == "reset":
        return {"action": action}
    if config is None:
        config = MANISKILL_PROFILES[profile]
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


def _validate_env_command(payload: dict, metadata: dict) -> dict:
    action = payload.get("action")
    if action == "reset":
        return {"action": action}
    if action == "camera":
        camera = payload.get("camera")
        if not isinstance(camera, str) or camera not in metadata.get("cameras", ()):
            raise LiveError(400, "Choose an available camera.")
        return {"action": action, "camera": camera}
    if action == "camera_retry" and metadata.get("viewer"):
        return {"action": action}
    if action == "camera_view":
        if (metadata.get("viewer") or {}).get("mode") != "native":
            raise LiveError(409, "The current camera has a fixed viewpoint.")
        command = {"action": action}
        for name, low, high in (("panX", -1, 1), ("panY", -1, 1), ("zoom", 0.65, 4)):
            value = payload.get(name)
            if value is None or type(value) not in (int, float) or not low <= value <= high:
                raise LiveError(400, "Choose a view within the pan and zoom limits.")
            command[name] = value
        return command
    if action == "native":
        shape = metadata.get("actionSpec", {}).get("shape")
        values = payload.get("values")
        if not shape or not isinstance(values, list) or len(values) != prod(shape):
            raise LiveError(400, f"Provide a native action with shape {shape}.")
        try:
            valid = all(type(value) in (float, int) and isfinite(value) for value in values)
        except OverflowError:
            valid = False
        if not valid:
            raise LiveError(400, "Native action values must be finite numbers.")
        return {"action": action, "values": values}
    if action == "evaluate":
        if not metadata.get("canEvaluate"):
            raise LiveError(409, "A MobilePush goal check is unavailable for this episode.")
        return {"action": action}
    if action == "move":
        controls = metadata["controls"]
        config = {
            "base": controls["base"],
            "strafe": controls["strafe"],
            "gripper": controls["gripper"],
            "arms": [arm["id"] for arm in controls["arms"]],
            "joints": [joint["id"] for joint in controls["joints"]],
        }
        return _validate_command(payload, "", controls["mode"], config=config)
    raise LiveError(400, "Invalid command for this environment.")


class Dispatcher:
    """All methods run under the session lock. Only one worker operation can be active."""

    def __init__(self, on_disconnect):
        self._on_disconnect = on_disconnect

    def dispatch(self, session, payload):
        action = payload.get("action")
        if not isinstance(action, str):
            raise LiveError(400, "Choose a live action.")
        if session.control_mode != "native":
            if session.state != "ready" and not (session.state == "ended" and action == "reset"):
                raise LiveError(409, "This live session cannot accept that command right now.")
            self.send(
                session,
                _validate_command(payload, session.profile, session.control_mode, config=session.config),
            )
            return

        if action in _CAMERA_ACTIONS:
            self._camera(session, payload)
            return
        if session.compatibility:
            payload = session.compatibility.bind(session, payload)
        self._authorize(session, payload)
        if action == "record_begin":
            self._begin_recording(session, payload)
        elif action == "record_start":
            take_id = LegacyRecording.restart(session)
            self._transition(session, "reset", initial_take_id=take_id)
            session.compatibility = LegacyRecording()
        elif action in ("record_save", "reset"):
            self._transition(session, action)
        elif action in _AGENT_ACTIONS:
            session.agent.command(session, payload)
            self.advance(session)
        else:
            self._manual(session, payload)

    @staticmethod
    def _authorize(session, payload):
        action = payload["action"]
        if payload.get("controlToken") != session.control_token:
            raise LiveError(409, "Control changed. Refresh the session before sending another command.")
        if action == "record_begin" or "episodeId" in payload:
            episode_id = session.metadata.get("episodeId")
            if not episode_id or payload.get("episodeId") != episode_id:
                raise LiveError(409, "The episode changed. Review the current scene.")
        if action in ("move", "native", "record_begin"):
            expected = payload.get("expectedStep")
            if type(expected) is not int or expected != session.step:
                raise LiveError(409, "The simulator has advanced. Review the current step before moving.")

    def _manual(self, session, payload):
        if session.state != "ready":
            raise LiveError(409, "This live session cannot accept that command right now.")
        if session.agent.owner != "manual":
            raise LiveError(409, "Take over to use manual controls.")
        if session.metadata.get("viewer") and (session.frame is None or session.metadata.get("cameraError")):
            raise LiveError(409, "Wait for a camera frame before moving the robot.")
        command = _validate_env_command(payload, session.metadata)
        if command["action"] == "evaluate" and session.recording:
            raise LiveError(409, "Save the take before checking the MobilePush goal.")
        self.send(session, command)

    def _camera(self, session, payload):
        if session.state not in ("ready", "ended", "busy"):
            raise LiveError(409, "Wait for the simulator to finish starting.")
        command = _validate_env_command(payload, session.metadata)
        if session.state != "busy":
            self.send(session, command)
            return
        request = session.agent.request
        if session.metadata.get("viewer") and request and request.name != "observe" and not request.cancelled:
            # The trajectory loop coalesces camera gestures between ticks.
            self.send(session, command)
        else:
            session.camera_command = command

    def _begin_recording(self, session, payload):
        """Capture a confirmed frame, or reset only and wait for a new frame confirmation."""
        if not session.recording_available:
            raise LiveError(503, "Interactive recording is unavailable.")
        if session.state != "ready" or session.deferred or session.recording:
            raise LiveError(409, "Wait for a ready scene without an active recording.")
        if session.agent.owner != "manual":
            raise LiveError(409, "Take over before starting a recording.")
        reset = payload.get("reset", False)
        if type(reset) is not bool:
            raise LiveError(400, "The recording reset flag must be true or false.")
        version = payload.get("frameVersion")
        if type(version) is not int or version < 1:
            raise LiveError(400, "Provide the displayed frame version.")
        if (
            session.frame is None
            or version != session.frame_version
            or session.frame_step != session.step
            or session.metadata.get("cameraError")
        ):
            raise LiveError(409, "Wait for the current task image before recording.")

        instruction = None
        if "instruction" in payload:
            session.agent.require(session)
            instruction = session.agent.validate_instruction(payload["instruction"])
        if reset:
            # No saved intent here. If the browser closes, changes tabs or loses
            # the lease before displaying the reset, nothing starts by itself.
            self._transition(session, "reset")
            return
        if not session.recording_ready:
            raise LiveError(409, "Reset and display the initial scene before recording.")
        session.take_id = uuid4().hex
        session.rotate_control()
        self.send(session, {"action": "record_begin", "takeId": session.take_id})
        if instruction is not None and session.state == "busy":
            session.agent.queue(session, instruction, previous=None)

    def _transition(self, session, action, *, initial_take_id=None):
        if session.state not in ("ready", "ended", "busy"):
            raise LiveError(409, "Wait for the simulator to finish starting.")
        if session.deferred is not None:
            raise LiveError(409, "A recording or episode change is already pending.")
        if action == "reset" and session.metadata.get("recovery") == "reconnect":
            raise LiveError(409, "Stop and reconnect to a fresh remote episode.")
        if action == "record_save":
            if not session.recording:
                raise LiveError(409, "There is no active take to save.")
            command = {"action": action, "reason": "saved"}
        else:
            command = {"action": "reset"}
            if initial_take_id:
                session.take_id = initial_take_id
                command["initialTakeId"] = initial_take_id
        session.agent.release(session, clear_instruction=action != "record_save")
        session.camera_command = None
        if session.state == "busy":
            session.deferred = command
        else:
            self.send(session, command)

    def advance(self, session):
        """Prioritize episode/ownership changes over camera gestures and agent work."""
        session.agent.settle(session)
        if session.state not in ("ready", "ended"):
            return
        if session.deferred is not None:
            command, session.deferred = session.deferred, None
            self.send(session, command)
        elif session.camera_command is not None:
            command, session.camera_command = session.camera_command, None
            self.send(session, command)
        else:
            session.agent.start_pending(session)

    def send(self, session, command):
        action = command["action"]
        if session.control_mode == "native" and action in ("move", "native", "agent_skill", "record_begin"):
            command = {**command, "binding": session.motion_binding()}
        if action == "reset":
            session.clear_frame()
        try:
            session.connection.send(command)
        except (EOFError, OSError):
            self._on_disconnect(session, session.process.exitcode)
            if session.agent.request is not None:
                session.agent.fail_request(session.error)
        else:
            session.state = "busy"
