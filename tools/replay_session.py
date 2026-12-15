"""Dashboard session state and command validation, independent of simulator imports."""

from __future__ import annotations

import multiprocessing
from dataclasses import dataclass, field
from math import isfinite, prod
from multiprocessing.connection import Connection
from time import monotonic
from uuid import uuid4

from tools.replay_agent import AgentRun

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
            if type(value) not in (int, float) or not low <= value <= high:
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
class _AgentControl:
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

    def describe(self, error):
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
    preview_workspace: bool = False
    recording_workspace: bool = False
    task_id: str | None = None
    launch_options: dict = field(default_factory=dict)
    agent: _AgentControl = field(default_factory=_AgentControl)

    control_token: str = field(default_factory=lambda: uuid4().hex)

    def rotate_control(self):
        # A new episode, owner, agent instruction or take invalidates every older tab.
        self.control_token = uuid4().hex

    @property
    def step(self):
        return self.metadata.get("step", self.metadata.get("episode", {}).get("controlStep", 0))

    def motion_binding(self):
        return {
            "takeId": (self.metadata.get("recording") or {}).get("id"),
            "episodeId": self.metadata.get("episodeId"),
            "expectedStep": self.step,
        }

    def authorize(self, payload):
        if payload.get("controlToken") != self.control_token:
            raise LiveError(409, "Control changed. Refresh the session before sending another command.")
        if payload["action"] in ("move", "native"):
            recording = self.metadata.get("recording") or {}
            if self.recording_workspace and (
                recording.get("state") != "recording" or recording.get("id") != self.take_id
            ):
                raise LiveError(409, "Start a take before moving the robot.")
            expected = payload.get("expectedStep")
            if type(expected) is not int or expected != self.step:
                raise LiveError(409, "The simulator has advanced. Review the current step before moving.")

    def status(self) -> dict:
        status = {
            **self.metadata,
            "id": self.id,
            "profile": self.profile,
            "taskId": self.task_id,
            "launchOptions": dict(self.launch_options),
            "controlMode": self.control_mode,
            "workspace": "record" if self.recording_workspace else "live",
            "state": self.state,
            "frameVersion": self.frame_version,
            "frameAgeSeconds": (
                None if self.frame_received_at is None else monotonic() - self.frame_received_at
            ),
            "error": self.error,
        }
        if self.task is not None:
            status["task"] = self.task
        if self.frame_step is not None:
            status["frameStep"] = self.frame_step
        if self.preview_workspace:
            status.setdefault("preview", True)
            status.setdefault("previewReady", False)
        return status
