"""Serve the Alpha Gym replay dashboard and recordings over loopback."""

import argparse
import errno
import json
import os
import re
import stat
from contextlib import ExitStack, contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PureWindowsPath
from urllib.parse import parse_qs, urlsplit

from tools.replay_benchmark_runtime import BenchmarkRuntime
from tools.replay_env_catalog import EnvRuntime
from tools.replay_runtime import SimulatorRuntime

HOST = "127.0.0.1"
REPOSITORY = Path(__file__).resolve().parents[1]
STATIC_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/replay.css": ("replay.css", "text/css; charset=utf-8"),
    "/replay.js": ("replay.js", "text/javascript; charset=utf-8"),
    "/live.js": ("live.js", "text/javascript; charset=utf-8"),
}
LIVE_SESSIONS = "/api/live/sessions"
LIVE_SESSION_PATH = re.compile(rf"{LIVE_SESSIONS}/([a-zA-Z0-9_-]+)(/command|/frame\.jpg)?")
BYTE_RANGE = re.compile(r"bytes=(\d*)-(\d*)", re.ASCII)
MAX_JSON_BYTES = 4096
COPY_CHUNK_BYTES = 256 * 1024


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


class ReplayServer(ThreadingHTTPServer):
    def __init__(
        self,
        port=8000,
        *,
        repository=REPOSITORY,
        manager=None,
        sim_python=None,
        benchmark_python=None,
        libero_python=None,
        remote_python=None,
        autolife_endpoint=None,
        behavior_endpoint=None,
        mobile_push_config=None,
    ):
        from tools.replay_sim import LiveError, LiveManager

        self.web_root = repository / "web"
        self.output_root = repository / "outputs"
        self.live_error = LiveError
        self.runtime = SimulatorRuntime(repository, sim_python) if manager is None else None
        self.benchmark_runtime = BenchmarkRuntime(repository, benchmark_python) if manager is None else None
        super().__init__((HOST, port), ReplayHandler)
        self.live = (
            manager
            if manager is not None
            else LiveManager(
                launcher=self.runtime.launch,
                benchmark_runtime=self.benchmark_runtime,
                env_runtime=EnvRuntime(
                    repository,
                    benchmark_python=benchmark_python,
                    libero_python=libero_python,
                    remote_python=remote_python,
                    autolife_endpoint=autolife_endpoint,
                    behavior_endpoint=behavior_endpoint,
                    archive_config=mobile_push_config,
                ),
            )
        )

    def server_close(self):
        super().server_close()
        if hasattr(self, "live"):
            self.live.close()


class ReplayHandler(BaseHTTPRequestHandler):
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
            if self.command in {"GET", "HEAD"}:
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
            if self.handle_live_request(request.path):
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

    def read_json(self, expected):
        if self.headers.get_content_type() != "application/json":
            raise RequestError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Send an application/json body.")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or self.headers.get("Transfer-Encoding"):
            raise RequestError(HTTPStatus.BAD_REQUEST, "Send a fixed-length JSON body.")
        if not lengths[0].isascii() or not lengths[0].isdigit():
            raise RequestError(HTTPStatus.BAD_REQUEST, "Send a fixed-length JSON body.")
        length = int(lengths[0])
        if length > MAX_JSON_BYTES:
            raise RequestError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "JSON body is too large.")
        payload = json.loads(self.rfile.read(length))
        if not isinstance(payload, dict) or expected not in payload:
            raise RequestError(HTTPStatus.BAD_REQUEST, f"Provide a JSON object with a {expected} field.")
        return payload

    def handle_live_request(self, path):
        manager = self.server.live
        if path == "/api/live/profiles" and self.command == "GET":
            response = {"profiles": manager.profiles()}
            if self.server.runtime is not None:
                response["runtime"] = self.server.runtime.describe()
                response["benchmarkRuntime"] = self.server.benchmark_runtime.describe()
            self.send_json(HTTPStatus.OK, response)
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
            self.send_json(HTTPStatus.ACCEPTED, manager.create(payload["profile"], **options))
            return True

        match = LIVE_SESSION_PATH.fullmatch(path)
        if match is None:
            return False
        session, action = match.groups()
        if action == "/command" and self.command == "POST":
            self.send_json(HTTPStatus.ACCEPTED, manager.command(session, self.read_json("action")))
        elif action == "/frame.jpg" and self.command == "GET":
            frame = manager.frame(session)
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

    def serve_asset(self, path):
        name, content_type = STATIC_ASSETS[path]
        try:
            with open_relative(self.server.web_root, (name,), file=True) as descriptor:
                if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                    raise RequestError(HTTPStatus.NOT_FOUND, "Page not found.")
                with os.fdopen(descriptor, "rb", closefd=False) as asset:
                    data = asset.read()
        except OSError:
            raise RequestError(HTTPStatus.NOT_FOUND, "Page not found.") from None
        self.send_bytes(HTTPStatus.OK, content_type, data)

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
        if not parts or not parts[-1].lower().endswith(".mp4"):
            raise RequestError(HTTPStatus.NOT_FOUND, "MP4 recording not found.")
        try:
            with open_relative(self.server.output_root, parts, file=True) as descriptor:
                metadata = os.fstat(descriptor)
                if not stat.S_ISREG(metadata.st_mode):
                    raise RequestError(HTTPStatus.NOT_FOUND, "MP4 recording not found.")
                self.stream_recording(descriptor, metadata.st_size)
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

    def stream_recording(self, descriptor, size):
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
        self.send_header("Content-Type", "video/mp4")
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
    parser.add_argument("--sim-python", help="Python executable for live ManiSkill workers")
    parser.add_argument("--benchmark-python", help="Python executable with alpha_gym's PyBullet dependencies")
    parser.add_argument("--libero-python", help="LIBERO-Pro Python launcher")
    parser.add_argument("--remote-python", help="Python executable with alpha_gym's RemoteSim client")
    parser.add_argument("--autolife-endpoint", help="RemoteSim address of a running Autolife worker")
    parser.add_argument("--behavior-endpoint", help="RemoteSim address of a running BEHAVIOR-1K worker")
    parser.add_argument(
        "--mobile-push-config", help="MobilePush path config for archive discovery and goal checks"
    )
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")

    try:
        server = ReplayServer(
            args.port,
            sim_python=args.sim_python,
            benchmark_python=args.benchmark_python,
            libero_python=args.libero_python,
            remote_python=args.remote_python,
            autolife_endpoint=args.autolife_endpoint,
            behavior_endpoint=args.behavior_endpoint,
            mobile_push_config=args.mobile_push_config,
        )
    except OSError as error:
        parser.exit(1, f"Couldn’t start the replay server on {HOST}:{args.port}. {error.strerror}.\n")

    with server:
        print(f"Alpha Gym replay is available at http://{HOST}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
