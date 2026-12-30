"""Serve the Alpha Gym simulator dashboard and recordings over loopback."""

import argparse
import errno
import json
import os
import re
import stat
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryFile
from urllib.parse import parse_qs, urlsplit

from .data_api import DataAPI
from .playback import (
    TakeInProgress,
    export_take,
    list_takes,
    load_take_step,
    playback_take,
)
from .replay_agent import DEFAULT_EFFORT, DEFAULT_MODEL, CodexRunner
from .replay_benchmark_runtime import BenchmarkRuntime
from .replay_env_catalog import EnvRuntime
from .runtime import SimulatorRuntime

HOST = "127.0.0.1"
REPOSITORY = Path(__file__).resolve().parents[2]
STATIC_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    **{
        f"/{name}.js": (f"{name}.js", "text/javascript; charset=utf-8")
        for name in (
            "simulator",
            "live_transport",
            "session",
            "controls",
            "episode",
            "viewer",
            "camera_view",
            "agent",
            "recording",
            "case_fields",
            "case_setup",
            "playback",
            "data_engine",
            "data_comparison",
            "data_viewer",
            "data_inspector",
            "data_overview",
            "data_files",
            "data_arrays",
            "data_timeline",
            "data_browser",
            "data_ui",
        )
    },
    **{
        f"/styles/{name}.css": (f"styles/{name}.css", "text/css; charset=utf-8")
        for name in (
            "workspace",
            "simulator",
            "data_engine",
            "data_viewer",
            "data_browser",
            "data_inspector",
            "data_files",
        )
    },
}
LIVE_SESSIONS = "/api/live/sessions"
LIVE_SESSION_PATH = re.compile(rf"{LIVE_SESSIONS}/([a-zA-Z0-9_-]+)(/command|/frame\.jpg|/agent)?")
TAKES = "/api/recordings/takes"
TAKES_PATH = re.compile(rf"{TAKES}/([a-f0-9]{{32}})(?:/(bundle\.zip|steps/([0-9]{{1,12}})))?")
TAKE_FILE = re.compile(r"interactive/[a-f0-9]{32}/(steps\.jsonl|frames/[0-9]{8}\.jpg)")
BYTE_RANGE = re.compile(r"bytes=(\d*)-(\d*)", re.ASCII)
MAX_JSON_BYTES = 4096
COPY_CHUNK_BYTES = 256 * 1024
DASHBOARD_API_VERSION = 2


class RequestError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def output_parts(query):
    values = parse_qs(query, keep_blank_values=True, errors="strict", max_num_fields=1)
    if set(values) - {"path"}:
        raise ValueError("Invalid recording path.")
    path = values.get("path", [""])[0]
    if not path:
        return ()
    parts = tuple(path.split("/"))
    if (
        "\\" in path
        or "\x00" in path
        or any(part in {"", ".", ".."} or PureWindowsPath(part).drive for part in parts)
    ):
        raise ValueError("Invalid recording path.")
    return parts


@contextmanager
def open_relative(root, parts, file=False):
    """Open a validated relative path without following any symlinks."""
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        descriptor = os.open(root, directory_flags)
        stack.callback(os.close, descriptor)
        for part in parts[:-1] if file else parts:
            descriptor = os.open(part, directory_flags, dir_fd=descriptor)
            stack.callback(os.close, descriptor)

        if file:
            file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            descriptor = os.open(parts[-1], file_flags, dir_fd=descriptor)
            stack.callback(os.close, descriptor)
        yield descriptor


def byte_range(header, size):
    """Return inclusive bounds for a single range or None for a full response."""
    match = BYTE_RANGE.fullmatch(header.strip()) if header and size else None
    if match is None:
        return None
    first, last = match.groups()
    try:
        if first:
            start = int(first)
            end = int(last) if last else size - 1
            if end < start and last:
                return None
        elif last:
            start = max(0, size - int(last))
            end = size - 1
        else:
            return None
    except ValueError:
        return None
    if start >= size:
        raise RequestError(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, "Range starts outside the recording.")
    return start, min(end, size - 1)


def _snapshot_assets(root):
    assets = {}
    for name, content_type in set(STATIC_ASSETS.values()):
        try:
            with open_relative(root, name.split("/"), file=True) as descriptor:
                if stat.S_ISREG(os.fstat(descriptor).st_mode):
                    with os.fdopen(descriptor, "rb", closefd=False) as asset:
                        assets[name] = content_type, asset.read()
        except OSError:
            continue
    return assets


class ReplayServer(ThreadingHTTPServer):
    def __init__(
        self,
        port=8000,
        *,
        repository=REPOSITORY,
        data_root=None,
        manager=None,
        sim_python=None,
        benchmark_python=None,
        libero_python=None,
        classic_python=None,
        managed_profile=None,
        robocasa_python=None,
        remote_python=None,
        autolife_endpoint=None,
        autolife_tunnel=None,
        behavior_endpoint=None,
        mobile_push_config=None,
        codex=None,
        agent_model=None,
        agent_effort=None,
    ):
        from .dispatcher import LiveError
        from .session import LiveManager

        self.web_root = repository / "web"
        bundled = REPOSITORY / "alpha_gym" / "dashboard" / "web"
        if bundled.is_dir() and repository == REPOSITORY:
            self.web_root = bundled
            repository = Path.cwd()
        self.assets = _snapshot_assets(self.web_root)
        asset_bytes = b"".join(self.assets[name][1] for name in sorted(self.assets))
        self.build = sha256(asset_bytes).hexdigest()[:12]
        # A stdlib-only checkout can always play saved takes. Resolve simulators
        # only in a host environment with the catalog dependencies available.
        self.recordings_only = any(find_spec(name) is None for name in ("numpy", "yaml", "PIL"))
        self.output_root = repository / "outputs"
        self.recording_root = self.output_root / "interactive"
        self.live_error = LiveError
        self.runtime = SimulatorRuntime(repository, sim_python) if manager is None else None
        self.benchmark_runtime = BenchmarkRuntime(repository, benchmark_python) if manager is None else None
        self.agent_model = agent_model or os.environ.get("ALPHA_GYM_AGENT_MODEL", DEFAULT_MODEL)
        self.agent_effort = agent_effort or os.environ.get("ALPHA_GYM_AGENT_EFFORT", DEFAULT_EFFORT)
        self.autolife_tunnel = autolife_tunnel
        self.env_runtime = (
            EnvRuntime(
                repository,
                benchmark_python=benchmark_python,
                libero_python=libero_python,
                classic_python=classic_python,
                managed_profile=managed_profile,
                robocasa_python=robocasa_python,
                remote_python=remote_python,
                autolife_endpoint=autolife_endpoint,
                autolife_tunnel=autolife_tunnel,
                behavior_endpoint=behavior_endpoint,
                archive_config=mobile_push_config,
            )
            if manager is None
            else None
        )
        # Only the offline inspector reads this directory. A custom run must
        # never become the recording destination or the media browser root.
        if data_root is not None:
            data_root = Path(data_root).expanduser().absolute()
            if data_root.is_symlink() or not data_root.is_dir():
                raise ValueError("--data-root must be an existing directory, not a symbolic link")
        self.data_api = DataAPI(data_root or self.output_root, self.env_runtime)
        super().__init__((HOST, port), ReplayHandler)
        if manager is not None:
            self.live = manager
        else:
            assert self.runtime is not None
            self.live = LiveManager(
                launcher=self.runtime.launch,
                benchmark_runtime=self.benchmark_runtime,
                env_runtime=self.env_runtime,
                recording_root=self.recording_root,
                agent_runner=CodexRunner(
                    codex or os.environ.get("ALPHA_GYM_CODEX", "codex"),
                    self.agent_model,
                    self.agent_effort,
                    f"http://{HOST}:{self.server_port}",
                ),
            )

    def server_close(self):
        super().server_close()
        self.data_api.close()
        if hasattr(self, "live"):
            self.live.close()
        if self.autolife_tunnel is not None:
            self.autolife_tunnel.close()


class ReplayHandler(BaseHTTPRequestHandler):
    server: ReplayServer

    def do_GET(self):
        self.handle_replay_request()

    def do_HEAD(self):
        self.handle_replay_request()

    def do_POST(self):
        self.handle_replay_request()

    def do_DELETE(self):
        self.handle_replay_request()

    def handle_replay_request(self):
        port = self.server.server_port
        allowed_hosts = {f"{HOST}:{port}", f"localhost:{port}"}
        if port == 80:
            allowed_hosts.update((HOST, "localhost"))
        try:
            hosts = self.headers.get_all("Host", [])
            if len(hosts) != 1 or hosts[0].lower() not in allowed_hosts:
                raise RequestError(HTTPStatus.FORBIDDEN, "Use the local replay server address.")
            host = hosts[0].lower()
            if self.command in {"POST", "DELETE"}:
                origins = self.headers.get_all("Origin", [])
                if origins and origins != [f"http://{host}"]:
                    raise RequestError(HTTPStatus.FORBIDDEN, "Live controls require the same origin.")

            request = urlsplit(self.path)
            if request.path.startswith("/api/data-engine/") and not self.server.recordings_only:
                self.server.data_api.handle(
                    self, request.path.removeprefix("/api/data-engine/"), request.query
                )
                return
            if self.command in {"GET", "HEAD"}:
                if request.path == "/api/dashboard":
                    self.send_json(
                        HTTPStatus.OK,
                        {
                            "apiVersion": DASHBOARD_API_VERSION,
                            "recordingsOnly": self.server.recordings_only,
                            "build": self.server.build,
                            "runtime": {
                                "agentModel": self.server.agent_model,
                                "agentEffort": self.server.agent_effort,
                            },
                        },
                    )
                    return
                if request.path in STATIC_ASSETS:
                    self.serve_asset(request.path)
                    return
                if request.path in {"/api/outputs", "/api/recording"}:
                    parts = output_parts(request.query)
                    if request.path == "/api/outputs":
                        self.serve_listing(parts)
                    else:
                        self.serve_recording(parts)
                    return
                if self.serve_take(request.path):
                    return
            if self.handle_live_request(request.path, request.query):
                return
            raise RequestError(HTTPStatus.NOT_FOUND, "Page not found.")
        except (RequestError, self.server.live_error) as error:
            self.send_json(error.status, {"error": str(error)})
        except ValueError:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid request."})
        except (BrokenPipeError, ConnectionResetError):
            # Browsers can drop a stream while seeking or opening another video.
            pass

    def send_bytes(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def send_json(self, status, value):
        self.send_bytes(status, "application/json; charset=utf-8", json.dumps(value).encode("utf-8"))

    def read_json(self, expected, *, limit=MAX_JSON_BYTES):
        if self.headers.get_content_type() != "application/json":
            raise RequestError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Send an application/json body.")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or self.headers.get("Transfer-Encoding"):
            raise RequestError(HTTPStatus.BAD_REQUEST, "Send a fixed-length JSON body.")
        if not lengths[0].isascii() or not lengths[0].isdigit():
            raise RequestError(HTTPStatus.BAD_REQUEST, "Send a fixed-length JSON body.")
        length = int(lengths[0])
        if length > limit:
            raise RequestError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "JSON body is too large.")
        payload = json.loads(self.rfile.read(length))
        if not isinstance(payload, dict) or expected not in payload:
            raise RequestError(HTTPStatus.BAD_REQUEST, f"Provide a JSON object with a {expected} field.")
        return payload

    def handle_live_request(self, path, query=""):
        manager = self.server.live
        if self.server.recordings_only and (
            path.startswith("/api/catalog/")
            or path == "/api/live/profiles"
            and parse_qs(query).get("catalog") == ["1"]
            or path == LIVE_SESSIONS
        ):
            raise RequestError(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "Install Alpha Gym in the dashboard Python environment to use live simulations.",
            )
        if path == "/api/live/session" and self.command == "GET":
            current = manager.current()
            if current is None and getattr(manager, "releasing", False):
                current = {"releasing": True}
            if current is None:
                self.send_response(HTTPStatus.NO_CONTENT)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
            else:
                self.send_json(HTTPStatus.OK, current)
            return True
        if path == "/api/live/profiles" and self.command == "GET":
            params = parse_qs(query, max_num_fields=2)
            if params.get("catalog") == ["1"] and hasattr(manager, "directory"):
                self.send_json(HTTPStatus.OK, {"profiles": manager.directory()})
                return True
            refresh = params.get("refresh") == ["1"]
            response = {"profiles": manager.profiles(refresh=True) if refresh else manager.profiles()}
            if self.server.runtime is not None and self.server.benchmark_runtime is not None:
                response["runtime"] = self.server.runtime.describe()
                response["benchmarkRuntime"] = self.server.benchmark_runtime.describe()
            self.send_json(HTTPStatus.OK, response)
            return True
        if path == "/api/catalog/runtime" and self.command == "GET" and self.server.env_runtime:
            params = parse_qs(query, max_num_fields=2)
            profile = params.get("profile", [""])[0]
            status = self.server.env_runtime.check_runtime(profile, refresh=params.get("refresh") == ["1"])
            self.send_json(HTTPStatus.OK, status)
            return True
        if path == "/api/catalog/mobile-index" and self.command == "POST":
            from alpha_gym.dashboard.catalog import refresh_layouts

            if self.read_json("profile") != {"profile": "autolife"}:
                raise RequestError(HTTPStatus.BAD_REQUEST, "Choose Autolife to refresh layouts.")
            try:
                count = refresh_layouts()
            except ValueError as error:
                raise RequestError(HTTPStatus.SERVICE_UNAVAILABLE, str(error)) from error
            self.send_json(HTTPStatus.OK, {"count": count})
            return True
        if path in {"/api/catalog/resolve", "/api/catalog/export"} and self.command == "POST":
            from alpha_gym.dashboard.catalog import export, resolve

            body = self.read_json("profile")
            args = (body["profile"], body.get("taskId"), body.get("options", {}))
            try:
                if path.endswith("/export"):
                    data = "".join(json.dumps(case, sort_keys=True) + "\n" for case in export(*args))
                    self.send_bytes(HTTPStatus.OK, "application/x-ndjson", data.encode())
                else:
                    self.send_json(HTTPStatus.OK, resolve(*args).record())
            except ValueError as error:
                raise RequestError(HTTPStatus.BAD_REQUEST, str(error)) from error
            return True
        if path == LIVE_SESSIONS and self.command == "POST":
            payload = self.read_json("profile")
            if not isinstance(payload["profile"], str):
                raise RequestError(HTTPStatus.BAD_REQUEST, "Profile must be a string.")
            options = {}
            if "controlMode" in payload:
                if payload["controlMode"] not in ("joint", "ee"):
                    raise RequestError(HTTPStatus.BAD_REQUEST, "Control mode must be joint or ee.")
                options["control_mode"] = payload["controlMode"]
            if "taskId" in payload:
                task_id = payload["taskId"]
                if not isinstance(task_id, str) or not task_id:
                    raise RequestError(HTTPStatus.BAD_REQUEST, "Task ID must be a non-empty string.")
                options["task_id"] = task_id
            if "options" in payload:
                if not isinstance(payload["options"], dict):
                    raise RequestError(HTTPStatus.BAD_REQUEST, "Launch options must be an object.")
                options["options"] = payload["options"]
            for flag in ("record", "preview"):
                if flag in payload:
                    if not isinstance(payload[flag], bool):
                        raise RequestError(
                            HTTPStatus.BAD_REQUEST, f"{flag.capitalize()} must be true or false."
                        )
                    options[flag] = payload[flag]
            self.send_json(HTTPStatus.ACCEPTED, manager.create(payload["profile"], **options))
            return True

        match = LIVE_SESSION_PATH.fullmatch(path)
        if match is None:
            return False
        session, action = match.groups()
        if action == "/command" and self.command == "POST":
            payload = self.read_json("action", limit=16384)
            self.send_json(HTTPStatus.ACCEPTED, manager.command(session, payload))
        elif action == "/agent" and self.command == "POST":
            auth = self.headers.get_all("Authorization", [])
            if len(auth) != 1 or "Origin" in self.headers:
                raise RequestError(HTTPStatus.FORBIDDEN, "A session-scoped agent connection is required.")
            payload = self.read_json("action", limit=65536)
            self.send_json(HTTPStatus.OK, manager.agent_api(session, auth[0], payload))
        elif action == "/frame.jpg" and self.command == "GET":
            versions = parse_qs(query, keep_blank_values=True, max_num_fields=2).get("version")
            if versions is None:
                frame = manager.frame(session)
            elif len(versions) == 1 and re.fullmatch(r"[1-9][0-9]{0,15}", versions[0]):
                frame = manager.frame(session, version=int(versions[0]))
            else:
                raise RequestError(HTTPStatus.BAD_REQUEST, "Provide one positive frame version.")
            if frame is None:
                raise RequestError(HTTPStatus.NOT_FOUND, "The first frame is not ready.")
            self.send_bytes(HTTPStatus.OK, "image/jpeg", frame)
        elif action is None and self.command == "GET":
            self.send_json(HTTPStatus.OK, manager.status(session))
        elif action is None and self.command == "DELETE":
            manager.delete(session)
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
        else:
            return False
        return True

    def serve_take(self, path):
        match = TAKES_PATH.fullmatch(path)
        if path != TAKES and match is None:
            return False
        active_ids = getattr(self.server.live, "active_take_ids", lambda: ())()
        if match is None:
            result = {"takes": list_takes(self.server.recording_root, active_ids=active_ids)}
        else:
            try:
                take_id, item, step = match.groups()
                if item == "bundle.zip":
                    with TemporaryFile() as bundle:
                        export_take(self.server.recording_root, take_id, bundle, active_ids=active_ids)
                        self.stream_recording(bundle.fileno(), bundle.tell(), mime_type="application/zip")
                    return True
                if step is not None:
                    result = load_take_step(self.server.recording_root, take_id, int(step))
                else:
                    result = playback_take(self.server.recording_root, take_id, active_ids=active_ids)
            except FileNotFoundError:
                raise RequestError(HTTPStatus.NOT_FOUND, "Interactive take not found.") from None
            except TakeInProgress as error:
                raise RequestError(HTTPStatus.CONFLICT, str(error)) from error
        self.send_json(HTTPStatus.OK, result)
        return True

    def serve_asset(self, path):
        name, _ = STATIC_ASSETS[path]
        asset = self.server.assets.get(name)
        if asset is None:
            raise RequestError(HTTPStatus.NOT_FOUND, "Page not found.")
        self.send_bytes(HTTPStatus.OK, *asset)

    def serve_listing(self, parts):
        entries = []
        try:
            with (
                open_relative(self.server.output_root, parts) as descriptor,
                os.scandir(descriptor) as children,
            ):
                for child in children:
                    if child.is_dir(follow_symlinks=False):
                        kind = "directory"
                    elif child.is_file(follow_symlinks=False):
                        kind = "file"
                    else:
                        continue
                    entries.append({"name": child.name, "kind": kind, "path": "/".join((*parts, child.name))})
        except OSError as error:
            if parts or not isinstance(error, FileNotFoundError):
                self.raise_output_error(error)

        entries.sort(
            key=lambda entry: (entry["kind"] != "directory", entry["name"].casefold(), entry["name"]),
        )
        self.send_json(HTTPStatus.OK, {"entries": entries})

    def serve_recording(self, parts):
        is_mp4 = bool(parts and parts[-1].lower().endswith(".mp4"))
        if not is_mp4 and TAKE_FILE.fullmatch("/".join(parts)) is None:
            raise RequestError(HTTPStatus.NOT_FOUND, "Recording file not found.")
        try:
            with open_relative(self.server.output_root, parts, file=True) as descriptor:
                metadata = os.fstat(descriptor)
                if not stat.S_ISREG(metadata.st_mode):
                    raise RequestError(HTTPStatus.NOT_FOUND, "Recording file not found.")
                mime_type = (
                    "video/mp4"
                    if is_mp4
                    else ("image/jpeg" if parts[-1].endswith(".jpg") else "application/x-ndjson")
                )
                self.stream_recording(descriptor, metadata.st_size, mime_type=mime_type)
        except (BrokenPipeError, ConnectionResetError):
            raise
        except OSError as error:
            self.raise_output_error(error)

    def raise_output_error(self, error):
        if error.errno in {errno.ENOENT, errno.ENOTDIR, errno.ELOOP}:
            raise RequestError(HTTPStatus.NOT_FOUND, "Output path not found.") from None
        if isinstance(error, PermissionError):
            raise RequestError(HTTPStatus.FORBIDDEN, "Output path is unreadable.") from None
        raise RequestError(HTTPStatus.INTERNAL_SERVER_ERROR, "Couldn’t read the output path.") from None

    def stream_recording(self, descriptor, size, *, mime_type="video/mp4"):
        header = (
            self.headers.get("Range") if self.command == "GET" and "If-Range" not in self.headers else None
        )
        try:
            bounds = byte_range(header, size)
        except RequestError as error:
            self.send_response(error.status)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        start, end = bounds if bounds is not None else (0, size - 1)
        remaining = end - start + 1
        self.send_response(HTTPStatus.PARTIAL_CONTENT if bounds is not None else HTTPStatus.OK)
        self.send_header("Content-Type", mime_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(remaining))
        self.send_header("Cache-Control", "no-store")
        if bounds is not None:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return

        os.lseek(descriptor, start, os.SEEK_SET)
        while remaining:
            chunk = os.read(descriptor, min(remaining, COPY_CHUNK_BYTES))
            if not chunk:
                break
            self.wfile.write(chunk)
            remaining -= len(chunk)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000, help="local port (default 8000)")
    parser.add_argument(
        "--data-root", type=Path, help="Read-only Data Engine catalog directory (default outputs/)"
    )
    parser.add_argument("--sim-python", help="Python executable for live ManiSkill workers")
    parser.add_argument("--benchmark-python", help="Python executable with alpha_gym's PyBullet dependencies")
    parser.add_argument("--managed-profile", help="Server-owned SSH launch profile for remote simulations")
    parser.add_argument("--libero-classic-python", help="LIBERO Classic launcher")
    parser.add_argument("--libero-python", "--libero-pro-python", help="LIBERO-Pro Python launcher")
    parser.add_argument("--robocasa-python", help="Python executable for the pinned RoboCasa365 runtime")
    parser.add_argument("--remote-python", help="Python executable with alpha_gym's RemoteSim client")
    parser.add_argument("--autolife-endpoint", help="RemoteSim address of a running Autolife worker")
    parser.add_argument("--autolife-ssh-host", help="SSH alias for an optional private Autolife tunnel")
    parser.add_argument("--autolife-ssh-port", type=int, help="Worker port on the SSH host's loopback")
    parser.add_argument("--behavior-endpoint", help="RemoteSim address of a running BEHAVIOR-1K worker")
    parser.add_argument(
        "--mobile-push-config", help="MobilePush path config for archive discovery and goal checks"
    )
    parser.add_argument("--codex", help="Codex executable for agent recording")
    parser.add_argument("--agent-model", help=f"Codex model for agent recording (default {DEFAULT_MODEL})")
    parser.add_argument(
        "--agent-effort", help=f"Codex reasoning effort for agent recording (default {DEFAULT_EFFORT})"
    )
    args = parser.parse_args()
    if args.managed_profile:
        args.managed_profile = str(Path(args.managed_profile).expanduser().resolve())
        os.environ["ALPHA_GYM_MANAGED_PROFILE"] = args.managed_profile
    if args.mobile_push_config:
        args.mobile_push_config = str(Path(args.mobile_push_config).expanduser().resolve())
        os.environ["ALPHA_GYM_MOBILE_PUSH_CONFIG"] = args.mobile_push_config
    tunnel = None
    if args.autolife_ssh_host is not None or args.autolife_ssh_port is not None:
        from .replay_tunnel import SSHTunnel

        endpoint = args.autolife_endpoint or os.environ.get("ALPHA_GYM_AUTOLIFE_ENDPOINT", "")
        match = re.fullmatch(r"127[.]0[.]0[.]1:([0-9]{1,5})", endpoint)
        if not match or not args.autolife_ssh_host or not args.autolife_ssh_port:
            parser.error(
                "Use --autolife-endpoint 127.0.0.1:PORT with --autolife-ssh-host and --autolife-ssh-port"
            )
        try:
            tunnel = SSHTunnel(args.autolife_ssh_host, int(match[1]), args.autolife_ssh_port)
        except ValueError as exc:
            parser.error(str(exc))
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")

    try:
        server = ReplayServer(
            args.port,
            data_root=args.data_root,
            sim_python=args.sim_python,
            benchmark_python=args.benchmark_python,
            libero_python=args.libero_python,
            classic_python=args.libero_classic_python,
            managed_profile=args.managed_profile,
            robocasa_python=args.robocasa_python,
            remote_python=args.remote_python,
            autolife_endpoint=args.autolife_endpoint,
            autolife_tunnel=tunnel,
            behavior_endpoint=args.behavior_endpoint,
            mobile_push_config=args.mobile_push_config,
            codex=args.codex,
            agent_model=args.agent_model,
            agent_effort=args.agent_effort,
        )
    except ValueError as error:
        parser.error(str(error))
    except OSError as error:
        parser.exit(1, f"Couldn’t start the replay server on {HOST}:{args.port}. {error.strerror}.\n")

    with server:
        print(f"Alpha Gym is available at http://{HOST}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
