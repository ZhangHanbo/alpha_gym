"""Windows control process. Sent via SSH stdin, executed using only the Python standard library."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import zipfile
from pathlib import Path


def _send(**values):
    print(json.dumps(values), flush=True)


@contextlib.contextmanager
def _lock(root: Path):
    """OS-owned byte-range lock. Never break another launcher's lock, even on a timeout."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / "session.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Busy. Another session is starting or using the managed simulator.") from exc
        yield


def _install(root, release, contents):
    if hashlib.sha256(contents).hexdigest() != release:
        raise ValueError("Runtime upload differs from the requested release.")
    destination = root / release
    with tempfile.TemporaryDirectory(dir=root) as directory, zipfile.ZipFile(io.BytesIO(contents)) as package:
        staging = Path(directory)
        for info in package.infolist():
            name = info.filename
            if not name.startswith("alpha_gym/") or ".." in name.split("/") or "\\" in name or ":" in name:
                raise ValueError("Invalid path in Alpha Gym runtime package.")
            package.extract(info, staging)
        (staging / "release.zip").write_bytes(contents)
        staging.rename(destination)
    return destination


def _release(root, digest):
    directory = root / digest
    if not directory.exists():
        _send(message="Installing a separate versioned Alpha Gym runtime…", upload=True)
        return _install(root, digest, base64.b64decode(sys.stdin.buffer.readline(), validate=False))
    contents = (directory / "release.zip").read_bytes()
    if hashlib.sha256(contents).hexdigest() != digest:
        raise RuntimeError("The staged Alpha Gym package changed. Check the release directory.")
    with zipfile.ZipFile(io.BytesIO(contents)) as package:
        actual = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}
        if actual != {*package.namelist(), "release.zip"} or any(
            (directory / name).read_bytes() != package.read(name) for name in package.namelist()
        ):
            raise RuntimeError("The staged Alpha Gym runtime was modified. Use an intact release.")
    return directory


def _alive(pid):
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        proc = kernel.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE, no stop or write access
        if not proc:
            return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER for a PID that no longer exists
        try:
            return kernel.WaitForSingleObject(ctypes.c_void_p(proc), 0) != 0
        finally:
            kernel.CloseHandle(ctypes.c_void_p(proc))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _resources(root, minimum):
    _send(message="Checking available GPU memory and disk space…")
    if shutil.disk_usage(root).free < 512 * 1024**2:
        raise RuntimeError("Insufficient disk space for an isolated worker.")
    program = shutil.which("nvidia-smi.exe") or r"C:\Windows\System32\nvidia-smi.exe"
    result = subprocess.run(
        [program, "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        timeout=12,
        check=True,
        capture_output=True,
        text=True,
    )
    available = int(result.stdout.strip())
    if available < minimum:
        raise RuntimeError(f"Busy. GPU has {available} MiB free, requires {minimum} MiB. Existing jobs kept.")
    return available


def _probe(root, request):
    """Read-only admission check. Never import Kit or acquire a simulator lease."""
    runtime = request["runtime"]
    if not Path(runtime["python"]).is_file():
        raise RuntimeError("Missing native Windows Python for the managed simulator")
    if not (Path(runtime["source"]) / "OmniGibson").is_dir() or not Path(runtime["data"]).is_dir():
        raise RuntimeError("Missing BEHAVIOR source tree or assets on the managed host")
    disk = next(folder for folder in (root, *root.parents) if folder.is_dir())
    available = _resources(disk, request["min_gpu_mib"])
    return dict(available_gpu_mib=available, minimum_gpu_mib=request["min_gpu_mib"], simulator_started=False)


def _publish(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(path)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _wait(seconds, disconnected):
    if disconnected.wait(seconds):
        raise RuntimeError("Dashboard disconnected.")


def _existing(root, identity, disconnected):
    pointer = root / "worker.json"
    if not pointer.exists():
        return None
    previous = _read(pointer)
    run = root / previous["launch"]
    status = run / "status.json"
    state = _read(status) if status.exists() else previous
    if not _alive(state["pid"]):
        return None
    if previous["identity"]["owner"] != identity["owner"] or state["identity"] != previous["identity"]:
        raise RuntimeError("Busy. This worker belongs to another profile.")
    if state.get("busy", True):
        raise RuntimeError("Busy. An existing worker is starting or holds a live episode. Retry later.")
    if state["identity"] == identity and not state["faulted"] and not (run / "retire").exists():
        return dict(state, reused=True)
    # A request is scoped to one random launch directory. The provider rechecks on its own
    # simulation thread that no episode exists before it ever agrees to shut down.
    _send(message="Waiting for this profile’s idle worker to release its previous scene…")
    (run / "retire").write_text(previous["launch"], encoding="ascii")
    for _ in range(120):
        if not _alive(state["pid"]):
            return None
        if _read(status)["busy"]:
            raise RuntimeError("Busy. The previous worker has an active episode.")
        _wait(0.25, disconnected)
    raise RuntimeError("Busy. Waiting for the previous worker to release resources. Retry shortly.")


def _launch(root, package, identity, request, disconnected):
    _resources(root, request["min_gpu_mib"])
    _wait(0, disconnected)
    launch = secrets.token_hex(16)
    run = root / launch
    run.mkdir()
    config = run / "start.json"
    _publish(config, {"identity": identity, "runtime": request["runtime"]})
    _send(message="Starting the isolated Isaac simulator and loading assets…")
    entry = package / "alpha_gym" / "remote" / "managed_runtime.py"
    args = [request["runtime"]["python"], "-I", "-B", "-u", "-X", "utf8", str(entry), str(config)]
    with (run / "worker.log").open("wb") as log:
        process = subprocess.Popen(
            args,
            cwd=run,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=0x00000208 if os.name == "nt" else 0,  # detached, new process group
        )
    try:
        _publish(root / "worker.json", {"launch": launch, "pid": process.pid, "identity": identity})
        for tick in range(2160):
            if process.poll() is not None:
                raise RuntimeError(f"Isaac stopped during startup. See {run / 'worker.log'}.")
            if (run / "status.json").exists():
                state = _read(run / "status.json")
                if state["identity"] != identity:
                    raise RuntimeError("Worker startup identity changed.")
                return dict(state, reused=False)
            if tick and tick % 60 == 0:
                _send(message=f"Waiting for Isaac to prepare this scene ({tick // 4} s)…")
            _wait(0.25, disconnected)
        raise RuntimeError("Isaac startup timed out. Check the worker log before retrying.")
    except BaseException:
        # Applies only to our own launch, even if Kit is still importing. Never kill a PID.
        (run / "retire").write_text(launch, encoding="ascii")
        raise


def _serve(request):
    root = Path(request["root"])
    if not root.is_absolute() or not root.name:
        raise ValueError("Use a dedicated absolute managed runtime directory.")
    if os.environ.get("OMNI_KIT_ACCEPT_EULA") != "YES":
        raise RuntimeError(
            "Isaac license acknowledgement missing in the Windows host environment "
            "(OMNI_KIT_ACCEPT_EULA). Only a licensed operator can enable this runtime."
        )
    if request.get("operation") == "probe_behavior":
        _send(ready=_probe(root, request))
        return
    identity = {key: request[key] for key in ("owner", "release", "case")}
    identity["runtime"] = hashlib.sha256(json.dumps(request["runtime"], sort_keys=True).encode()).hexdigest()
    with _lock(root):
        package = _release(root, request["release"])
        disconnected = threading.Event()

        def watch_stdin():
            try:
                os.read(sys.stdin.fileno(), 1)
            finally:
                disconnected.set()

        threading.Thread(target=watch_stdin, daemon=True).start()
        _wait(0, disconnected)
        _send(message="Checking exclusive ownership and looking for a matching idle worker…")
        ready = _existing(root, identity, disconnected)
        if ready is None:
            ready = _launch(root, package, identity, request, disconnected)
        _send(ready=ready)
        disconnected.wait()


if __name__ == "__main__":
    try:
        _serve(json.loads(sys.stdin.buffer.readline()))
    except Exception as error:
        _send(error=str(error))
