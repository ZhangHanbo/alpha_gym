"""Dashboard SSH forwarding, using local sockets and a fake OpenSSH master."""

import os
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import replay_tunnel


@pytest.fixture
def tunnel():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    managed = replay_tunnel.SSHTunnel("gpu-5090", port, 50051)
    yield managed
    managed.close()


@pytest.fixture
def ssh(monkeypatch):
    processes = []

    class Master:
        def __init__(self, args, **kwargs):
            assert isinstance(args, list) and not kwargs.get("shell")
            self.args = args
            self.control = Path(args[args.index("-S") + 1])
            self.control.touch()
            self.listener = None
            self.status = None
            self.stops = 0
            processes.append(self)

        def poll(self):
            return self.status

        def terminate(self):
            self.stops += 1
            self.status = -15
            if self.listener is not None:
                self.listener.close()

        def wait(self, timeout):
            assert self.status is not None

    def forward(args, **kwargs):
        master = processes[-1]
        assert not kwargs.get("shell")
        assert args[args.index("-F") + 1] == os.devnull
        assert args[args.index("-S") + 1] == str(master.control)
        assert args[args.index("-O") + 1] == "forward"
        master.forward = args[args.index("-L") + 1]
        local, port, remote, destination = master.forward.split(":")
        assert local == remote == "127.0.0.1"
        assert destination == "50051"
        master.listener = socket.socket()
        master.listener.bind((local, int(port)))
        master.listener.listen()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(replay_tunnel.subprocess, "Popen", Master)
    monkeypatch.setattr(replay_tunnel.subprocess, "run", forward)
    return processes


@pytest.mark.parametrize("host", ["-F", "user@host", "a;ls", "a\nb", "host:5050", "a b", "", None])
def test_host_requires_one_alias(host):
    with pytest.raises(ValueError, match="alias"):
        replay_tunnel.SSHTunnel(host, 50052, 50051)


@pytest.mark.parametrize("port", [0, -3, 65536, True, "50051", 0.5])
def test_ports_are_validated(port):
    with pytest.raises(ValueError, match="ports"):
        replay_tunnel.SSHTunnel("5090", port, 50051)
    with pytest.raises(ValueError, match="ports"):
        replay_tunnel.SSHTunnel("5090", 50051, port)


def test_concurrent_ensure_restart_and_owned_cleanup(tunnel, ssh):
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(lambda _: tunnel.ensure(), range(8))) == [None] * 8
    assert len(ssh) == 1
    first = ssh[0]
    assert first.args[-2:] == ["--", "gpu-5090"]
    assert {
        "-M",
        "-N",
        "BatchMode=yes",
        "ExitOnForwardFailure=yes",
        "ClearAllForwardings=yes",
        "GatewayPorts=no",
        "ServerAliveInterval=10",
        "ServerAliveCountMax=3",
        "ControlPersist=no",
    } <= set(first.args)
    assert first.forward == f"127.0.0.1:{tunnel.local_port}:127.0.0.1:50051"
    first.terminate()
    assert tunnel.ensure() is None
    assert len(ssh) == 2 and first.stops == 1
    assert not first.control.exists()
    tunnel.close()
    tunnel.close()
    assert ssh[1].stops == 1 and not ssh[1].control.exists()


@pytest.mark.parametrize("race", [False, True])
def test_foreign_listener_never_adopted_or_stopped(tunnel, ssh, monkeypatch, race):
    with socket.socket() as foreign:

        def occupy(*args, **kwargs):
            foreign.bind(("127.0.0.1", tunnel.local_port))
            foreign.listen()
            return SimpleNamespace(returncode=255)

        if race:
            monkeypatch.setattr(replay_tunnel.subprocess, "run", occupy)
        else:
            occupy()
        assert "port" in tunnel.ensure()
        assert len(ssh) == int(race)
        tunnel.close()
        with socket.create_connection(foreign.getsockname(), timeout=1):
            pass
        if race:
            assert ssh[0].stops == 1


def test_missing_client_and_unavailable_host_are_retryable(tunnel, ssh, monkeypatch):
    with monkeypatch.context() as patch:

        def missing(*args, **kwargs):
            raise FileNotFoundError("ssh")

        patch.setattr(replay_tunnel.subprocess, "Popen", missing)
        assert "OpenSSH" in tunnel.ensure()
    with monkeypatch.context() as patch:
        patch.setattr(replay_tunnel.os.path, "exists", lambda path: False)
        patch.setattr(replay_tunnel, "_START_TIMEOUT", 0)
        assert "timed out" in tunnel.ensure()
        assert ssh[0].stops == 1
    with monkeypatch.context() as patch:

        def timeout(*args, **kwargs):
            raise subprocess.TimeoutExpired("ssh", 2)

        patch.setattr(replay_tunnel.subprocess, "run", timeout)
        assert "SSH" in tunnel.ensure()
        assert ssh[1].stops == 1
    assert tunnel.ensure() is None
