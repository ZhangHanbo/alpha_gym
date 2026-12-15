"""Compatibility at the older recording API and direct worker entry points."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

MANISKILL_PROFILES: dict[str, dict] = {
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


@dataclass(frozen=True)
class LegacyRecording:
    """Translate old preview/record requests without a second simulation lifecycle."""

    preview: bool = False

    @staticmethod
    def normalize_receipt(session_id, metadata):
        # Workers predating episode IDs had a session-scoped, monotonic frame number.
        metadata.setdefault("episodeId", session_id)
        metadata.setdefault("recordingReady", metadata.get("previewReady", False))
        take = metadata.get("recording")
        if take and take["state"] != "recording":
            metadata["lastRecording"], metadata["recording"] = take, None

    def describe(self, status):
        status["workspace"] = "record"
        active = (status.get("recording") or {}).get("state") == "recording"
        if self.preview:
            status["preview"] = not active and not status.get("recordingNeedsReset")
            status["previewReady"] = status["recordingReady"]
        if not active and status.get("lastRecording"):
            status["recording"] = status["lastRecording"]

    def bind(self, session, payload):
        from .dispatcher import LiveError

        action = payload["action"]
        # Older preview clients returned the version of the displayed image only.
        if (
            self.preview
            and action == "record_begin"
            and not payload.get("reset")
            and not {"controlToken", "episodeId", "expectedStep"}.intersection(payload)
        ):
            return {
                **payload,
                "controlToken": session.control_token,
                "episodeId": session.metadata.get("episodeId"),
                "expectedStep": session.step,
            }
        if (
            action in ("native", "move")
            and not session.recording
            and payload.get("controlToken") == session.control_token
        ):
            raise LiveError(409, "Start a take before moving the robot.")
        return payload

    @staticmethod
    def restart(session):
        from .dispatcher import LiveError

        if session.compatibility and session.compatibility.preview:
            raise LiveError(409, "Start recording from the displayed scene.")
        if not session.recording_available:
            raise LiveError(503, "Interactive recording is unavailable.")
        if session.recording or session.state == "busy":
            raise LiveError(409, "Save this take before starting another.")
        return uuid4().hex

    @classmethod
    def direct_worker(cls, config):
        # Managed sessions apply compatibility at the client boundary. Some Python
        # callers of the old worker API still consume the original wire format.
        if not config.get("require_binding") and (config.get("preview") or config.get("initial_take_id")):
            return cls(preview=bool(config.get("preview")))
        return None

    def worker_command(self, command, session):
        from alpha_gym.control.native import CommandError

        action = command.get("action")
        if action == "record_start":
            if self.preview:
                raise CommandError("Use the task preview to start a take.")
            return {"action": "reset", "initialTakeId": command.get("takeId")}
        if session.state == "ended" or session.recording:
            return command
        if action in ("move", "native") or (action == "evaluate" and not session.final_hold):
            raise CommandError("Start a take before moving the robot in a recording-only session.")
        return command
