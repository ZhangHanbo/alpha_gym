"""Worker-owned recording lifecycle, reset identity and saved-take association."""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from pathlib import Path

from alpha_gym import __version__
from alpha_gym.control.native import CommandError
from alpha_gym.envs.cases import Case
from alpha_gym.recording.receipts import json_value

from .replay_take import TakeJournal, append_take_event

log = logging.getLogger(__name__)


def _source_provenance():
    source_root = Path(__file__).resolve().parents[2]
    result: dict[str, str | bool] = {"alphaGymVersion": __version__}
    if not (source_root / ".git").exists():
        return result
    try:
        git = ["git", "-C", str(source_root)]
        revision = subprocess.check_output([*git, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=2)
        workspace = subprocess.check_output(
            [*git, "status", "--porcelain", "--untracked-files=normal"],
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        result.update(alphaGymRevision=revision.decode("ascii").strip(), alphaGymDirty=bool(workspace))
    except (OSError, subprocess.SubprocessError):
        pass
    return result


class Recorder:
    """Keep only the active journal writable and remember the last playback reference."""

    def __init__(self, root, identity):
        self.root = root
        self.identity = identity
        self.provenance: dict | None = None
        self.active: TakeJournal | None = None
        self.last: dict | None = None
        self.last_episode: str | None = None

    @property
    def available(self):
        return self.root is not None

    def needs_reset(self, episode, step, state):
        return self.active is None and (self.last_episode == episode or step != 0 or state != "ready")

    def metadata(self, episode, step, state, *, frame_ready):
        needs_reset = self.needs_reset(episode, step, state)
        return {
            "recording": self.active.status() if self.active is not None else None,
            "lastRecording": self.last,
            "recordingAvailable": self.available,
            "recordingNeedsReset": needs_reset,
            "recordingReady": self.available and self.active is None and not needs_reset and frame_ready,
        }

    def start(self, take_id, *, env_id, task_id, initial, reset, info, action_spec):
        if not self.available:
            raise CommandError("Recording is unavailable for this session.")
        if self.active is not None:
            raise CommandError("A recording is already in progress.")
        fingerprint = json.dumps(initial, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if self.provenance is None:
            self.provenance = _source_provenance()
        identity = {
            **self.identity,
            "envId": env_id,
            "taskId": task_id,
            "provenance": self.provenance,
            "initialMeasuredStateSha256": hashlib.sha256(fingerprint.encode("utf-8")).hexdigest(),
            "verifiedReset": reset,
        }
        if "boot_id" in info:
            identity["remoteRuntime"] = {
                "bootId": info["boot_id"],
                "leaseSeconds": info.get("remote_lease_seconds"),
            }
        identity["case"] = Case.recording_request(identity)
        self.active = TakeJournal(
            self.root, take_id, identity=json_value(identity), initial=initial, action_spec=action_spec
        )
        return self.active

    def finish(self, episode, reason, *, partial=False):
        if self.active is not None:
            self.last = self.active.finish(reason, partial=partial)
            self.last_episode = episode
            self.active = None

    def diagnostic(self, episode, step, success, report):
        """Attach MobilePush diagnostics only to a take saved at this exact state."""
        if (
            self.last is None
            or self.last_episode != episode
            or self.last["reason"] != "saved"
            or self.last["steps"] != step
        ):
            return
        try:
            append_take_event(
                self.root,
                self.last["id"],
                {
                    "type": "post_take_diagnostic",
                    "step": step,
                    "message": "MobilePush goal reached." if success else "MobilePush goal not reached.",
                    "nativeMetrics": json_value(report),
                },
            )
        except (OSError, ValueError):
            log.exception("Could not associate the MobilePush diagnostic with its take")
