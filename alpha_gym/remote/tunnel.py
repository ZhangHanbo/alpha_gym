"""On-demand loopback forwarding for a dashboard-configured simulator host."""

import os
import re
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from threading import Lock

_START_TIMEOUT = 6.0


class SSHTunnel:
    """Own a foreground OpenSSH master and a single acknowledged local forward."""

    def __init__(self, host: str, local_port: int, remote_port: int):
        if not isinstance(host, str) or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,252}", host):
            raise ValueError("Use a configured SSH host alias without user names, ports or options.")
        if any(type(port) is not int or not 1 <= port <= 65535 for port in (local_port, remote_port)):
            raise ValueError("SSH forward ports must be integers from 1 through 65535.")
        self.host = host
        self.local_port = local_port
        self.remote_port = remote_port
        self._lock = Lock()
        self._master: subprocess.Popen[bytes] | None = None
        self._directory: tempfile.TemporaryDirectory[str] | None = None

    def ensure(self) -> str | None:
        """Return a short error on failure. Worker readiness is checked separately by the catalog."""
        with self._lock:
            if self._master is not None and self._master.poll() is None:
                return None
            self._stop()
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                    if os.name == "posix":
                        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    probe.bind(("127.0.0.1", self.local_port))
            except OSError:
                return f"Local port {self.local_port} is unavailable. Choose a free loopback port."
            try:
                error = self._start()
            except FileNotFoundError:
                error = "OpenSSH was not found. Install the SSH client or use an external tunnel."
            except (OSError, subprocess.SubprocessError):
                error = "Could not start SSH forwarding. Check the SSH client and host configuration."
            if error:
                self._stop()
            return error

    def _start(self) -> str | None:
        self._directory = tempfile.TemporaryDirectory(prefix="ag-ssh-")
        control = str(Path(self._directory.name) / "m")
        # Ignore any other forwards configured for the alias. Keep authentication,
        # host-key checks and jump hosts under the operator's normal SSH config.
        self._master = subprocess.Popen(
            [
                "ssh",
                "-N",
                "-T",
                "-M",
                "-S",
                control,
                "-o",
                "BatchMode=yes",
                "-o",
                "ExitOnForwardFailure=yes",
                "-o",
                "ClearAllForwardings=yes",
                "-o",
                "GatewayPorts=no",
                "-o",
                "ControlPersist=no",
                "-o",
                "ForkAfterAuthentication=no",
                "-o",
                "PermitLocalCommand=no",
                "-o",
                "ConnectTimeout=5",
                "-o",
                "ServerAliveInterval=10",
                "-o",
                "ServerAliveCountMax=3",
                "--",
                self.host,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + _START_TIMEOUT
        while not os.path.exists(control):
            if self._master.poll() is not None:
                return f"SSH to {self.host} failed. Check the host alias, known host key and batch login."
            if time.monotonic() >= deadline:
                return f"SSH to {self.host} timed out. Check connectivity and recheck the worker."
            time.sleep(0.05)

        # An open port alone cannot prove ownership. Require the private master
        # to acknowledge the bind, including when another listener won a race.
        forward = f"127.0.0.1:{self.local_port}:127.0.0.1:{self.remote_port}"
        result = subprocess.run(
            [
                "ssh",
                "-F",
                os.devnull,
                "-S",
                control,
                "-O",
                "forward",
                "-o",
                "BatchMode=yes",
                "-o",
                "ExitOnForwardFailure=yes",
                "-L",
                forward,
                "--",
                self.host,
            ],
            timeout=2,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if result.returncode or self._master.poll() is not None:
            return f"SSH could not forward local port {self.local_port}. Check the port and recheck."
        return None

    def _stop(self):
        master = self._master
        if master is not None and master.poll() is None:
            master.terminate()
            try:
                master.wait(timeout=1)
            except subprocess.TimeoutExpired:
                master.kill()
                master.wait()
        self._master = None
        if self._directory is not None:
            self._directory.cleanup()
            self._directory = None

    def close(self) -> None:
        with self._lock:
            self._stop()
