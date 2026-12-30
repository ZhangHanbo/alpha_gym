"""Launch one selected Isaac case through an operator-configured SSH alias."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import queue
import re
import socket
import subprocess
import threading
import time
import zipfile
from pathlib import Path

from alpha_gym.catalog import mobile_archive
from alpha_gym.catalog.native import AUTOLIFE, BEHAVIOR
from alpha_gym.simulations.isaac import autolife, behavior_challenge
from alpha_gym.simulations.isaac.mobile_push.contract import TASK_ID

from .client import Client

_KINDS = {AUTOLIFE: "autolife", BEHAVIOR: "behavior"}
_BOOTSTRAP = (
    "python3 -u -c 'import os,sys; "
    'exe=sys.argv[1]; os.execv(exe,[exe,"-I","-B","-u","-X","utf8","-c",'
    '"import sys,base64;exec(compile(base64.b64decode(sys.stdin.buffer.readline()),'
    "\\x27managed_host.py\\x27,\\x27exec\\x27))\"])' "
)


def _package(repository: Path) -> bytes:
    """Snapshot just the Alpha Gym runtime, including uncommitted fixes, without changing a checkout."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        for source in sorted((repository / "alpha_gym").rglob("*")):
            if source.suffix not in {".py", ".json", ".yaml", ".proto"} or source.is_symlink():
                continue
            path = source.relative_to(repository)
            if "assets" in path.parts or "__pycache__" in path.parts:
                continue
            info = zipfile.ZipInfo(path.as_posix())
            archive.writestr(info, source.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    return data.getvalue()


def _windows_executable(path):
    if not isinstance(path, str):
        raise ValueError("Configure a Windows Python executable.")
    match = re.fullmatch(r"([A-Za-z]):/([A-Za-z0-9_./-]+\.exe)", path.replace("\\", "/"))
    if not match or ".." in match[2].split("/"):
        raise ValueError("Configure a Windows Python executable with a drive letter and no spaces.")
    return f"/mnt/{match[1].lower()}/{match[2]}"


def _check_worker(client, case, ready):
    desc = client.descriptor
    if client.boot_id != ready["boot"] or desc.get("managed") != ready["identity"]:
        raise RuntimeError("Worker ownership, boot ID or runtime version differs. Retry the launch.")
    if desc.get("episode_busy"):
        raise RuntimeError("Busy. Another controller holds the worker lease.")
    if not desc.get("capabilities", {}).get("close_releases_episode") or not desc.get(
        "episode_lease_seconds"
    ):
        raise RuntimeError("The managed worker does not support episode leases.")
    if case["kind"] == "autolife":
        spec = autolife
        expected = {
            "scene": TASK_ID,
            "instance_id": case["instance_id"],
            "archive_sha256": case["archive_sha256"],
        }
        if "topdown_rgb" not in desc.get("cameras", {}):
            raise RuntimeError("Autolife needs a top-down camera.")
    else:
        spec = behavior_challenge
        expected = {k: case[k] for k in ("task", "split", "instance")}
        expected.update(scene=spec.SCENE, version=spec.VERSION, revision=spec.REVISION)
        if not set(spec.CAMERAS).issubset(desc.get("observation_cameras", ())):
            raise RuntimeError("Missing BEHAVIOR observation camera.")
    for key, value in expected.items():
        if desc.get(key) != value:
            raise RuntimeError(f"The worker's {key} differs from the requested case.")
    action = desc.get("action", {})
    if (action.get("contract"), action.get("frame"), action.get("dim")) != (
        spec.ACTION_CONTRACT,
        "joint",
        spec.ACTION_DIM,
    ):
        raise RuntimeError("The worker's native action specification differs from this version.")


class ManagedWorkers:
    """One dashboard session. The SSH command holds the atomic host lock until close or EOF."""

    def __init__(self, profile_path, repository, *, tunnel_factory):
        self.profile = json.loads(Path(profile_path).expanduser().read_text(encoding="utf-8"))
        self.repository = Path(repository)
        self.factory = tunnel_factory
        self.archive = self.profile.get("archive")
        self.host = self.profile.get("host", "")
        if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,252}", self.host):
            raise ValueError("Use a configured SSH alias as the managed worker host.")
        if not re.fullmatch(r"[0-9a-f]{32}", self.profile.get("owner", "")):
            raise ValueError("Configure a stable 32-digit hexadecimal owner ID for managed workers.")
        if not self.profile.get("root"):
            raise ValueError("Configure a dedicated Windows directory for managed workers.")
        self.process = None
        self.tunnel = None
        self._state = {"state": "idle"}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def status(self):
        return dict(self._state)

    def supports(self, env_id):
        return env_id in _KINDS and bool(self.profile.get(_KINDS[env_id]))

    def _case(self, env_id, task_id, options):
        if not self.supports(env_id):
            raise ValueError("The managed profile does not configure this simulator.")
        if env_id == BEHAVIOR:
            case = behavior_challenge.Case(task_id, options.get("split"), options.get("instance"))
            return dict(kind="behavior", **case.identity())
        archive = self.archive or mobile_archive()
        ids = [x["id"] if isinstance(x, dict) else x for x in archive["instances"]]
        digest = archive["sha256"]
        if not ids or not re.fullmatch(r"[0-9a-f]{64}", digest or ""):
            raise ValueError("Index the MobilePush archive before starting Autolife.")
        if task_id == "mobile_push":
            layout = options.get("instance_id")
            if options.get("archive_sha256") != digest:
                raise ValueError("The requested MobilePush archive hash differs from the configured version.")
        elif task_id == "free_play":
            layout = self.profile["autolife"].get("free_play", ids[0])
        else:
            raise ValueError("Choose MobilePush or free play.")
        if layout not in ids or not re.fullmatch(r"[A-Za-z0-9_.-]+", layout):
            raise ValueError("The selected layout is not in the configured MobilePush archive.")
        return dict(kind="autolife", instance_id=layout, archive_sha256=digest)

    def _runtime(self, kind):
        runtime = self.profile.get(kind)
        required = ["python", "config"] if kind == "autolife" else ["python", "source", "data"]
        if not isinstance(runtime, dict) or any(not isinstance(runtime.get(k), str) for k in required):
            raise ValueError(f"Configure {', '.join(required)} in the {kind} worker profile.")
        # The WSL-visible launcher can differ from the simulator's Windows virtualenv.
        python = _windows_executable(runtime["python"])
        if "host_python" in self.profile:
            python = _windows_executable(self.profile["host_python"])
        return python, runtime

    def probe_behavior(self):
        """Check host admission without packaging the repository, allocating a GPU or touching workers."""
        if self.process is not None:
            raise RuntimeError("Busy. Close the active managed session before checking admission.")
        python, runtime = self._runtime("behavior")
        request = {
            "operation": "probe_behavior",
            "root": self.profile["root"],
            "runtime": runtime,
            "min_gpu_mib": self.profile.get("min_gpu_mib", 10000),
        }
        try:
            return self._acquire(python, request, b"", lambda _: None, lambda: False)
        finally:
            self.close()

    def ensure(self, env_id, task_id, options, *, progress=lambda message: None, cancelled=lambda: False):
        if self.process is not None:
            raise RuntimeError("Busy. Close the active managed session before starting another.")
        case = self._case(env_id, task_id, options)
        python, runtime = self._runtime(case["kind"])

        def notify(message):
            if cancelled():
                raise RuntimeError("Managed launch cancelled.")
            self._state = {"state": "starting", "message": message}
            progress(message)

        notify("Checking the simulator host and runtime version…")
        archive = _package(self.repository)
        digest = hashlib.sha256(archive).hexdigest()
        request = {
            "release": digest,
            "owner": self.profile["owner"],
            "root": self.profile["root"],
            "runtime": runtime,
            "min_gpu_mib": self.profile.get("min_gpu_mib", 10000),
            "case": case,
        }
        try:
            ready = self._acquire(python, request, archive, notify, cancelled)
            identity = ready["identity"]
            expected = {key: request[key] for key in ("release", "case", "owner")}
            expected["runtime"] = hashlib.sha256(json.dumps(runtime, sort_keys=True).encode()).hexdigest()
            if identity != expected:
                raise RuntimeError("The host returned a different managed case, owner or release.")
            notify("Opening a private SSH tunnel…")
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            self.tunnel = self.factory(self.host, port, ready["port"])
            if error := self.tunnel.ensure():
                raise RuntimeError(error)
            endpoint = f"127.0.0.1:{port}"
            notify("Checking the case, worker boot ID, cameras and native action contract…")
            client = Client(endpoint, timeout=10)
            try:
                _check_worker(client, case, ready)
            finally:
                client.channel.close()  # A Describe probe must never issue Close or Reset.
            notify("Loading the selected scene and waiting for its first frame…")
            self._state = {"state": "ready", "release": digest, "reused": ready["reused"]}
            return endpoint
        except BaseException:
            self.close()
            raise

    def _acquire(self, python, request, archive, notify, cancelled):
        command = [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ClearAllForwardings=yes",
            "-o",
            "ConnectTimeout=12",
            "-o",
            "ServerAliveInterval=10",
            "-o",
            "ServerAliveCountMax=3",
            "--",
            self.host,
            _BOOTSTRAP + python,
        ]
        proc = self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        messages: queue.Queue = queue.Queue()
        script = Path(__file__).with_name("managed_host.py").read_bytes()

        def exchange():
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(base64.b64encode(script) + b"\n" + json.dumps(request).encode() + b"\n")
                proc.stdin.flush()
                for line in proc.stdout:
                    event = json.loads(line)
                    messages.put(event)
                    if event.get("upload"):
                        proc.stdin.write(base64.b64encode(archive) + b"\n")
                        proc.stdin.flush()
            except (OSError, ValueError):
                pass
            finally:
                messages.put(None)

        threading.Thread(target=exchange, daemon=True).start()
        deadline = time.monotonic() + (45 if request.get("operation") == "probe_behavior" else 600)
        while time.monotonic() < deadline:
            if cancelled():
                raise RuntimeError("Managed launch cancelled.")
            try:
                event = messages.get(timeout=0.2)
            except queue.Empty:
                continue
            if event is None:
                raise RuntimeError(
                    "Simulator host disconnected. Check SSH and the Windows runtime, then retry."
                )
            if "error" in event:
                raise RuntimeError(event["error"])
            if "ready" in event:
                return event["ready"]
            notify(event["message"])
        raise RuntimeError("Timed out waiting for the simulator. Check the managed worker logs and retry.")

    def close(self):
        if self.tunnel:
            self.tunnel.close()
            self.tunnel = None
        proc, self.process = self.process, None
        if proc is not None:
            # Closing the SSH process signals EOF even after a cancelled upload or a dead dashboard.
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            proc.stdin.close()
            proc.stdout.close()
        self._state = {"state": "idle"}
