"""Find a legacy RiseGym checkout and launch the dashboard worker against it."""

import argparse
import os
import shutil
import subprocess
import sys
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Lock

_RUNTIME_PROBE = """
import importlib.util
import sys

if sys.version_info < (3, 10):
    raise SystemExit('Python 3.10 or newer is required.')
packages = ('risegym', 'gymnasium', 'mani_skill', 'numpy', 'PIL', 'sapien', 'torch')
missing = [name for name in packages if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit('Missing simulator packages: ' + ', '.join(missing) + '.')
"""
_SETUP_HELP = "Set --sim-python or RISEGYM_SIM_PYTHON to a Python environment with ManiSkill and Pillow."
_CHECKOUT_HELP = "Set --sim-checkout or RISEGYM_SIM_CHECKOUT to the legacy RiseGym replay checkout."
_WORKER_BOOTSTRAP = """
import sys

sys.path.insert(0, sys.argv.pop(1))
from tools.replay_runtime import main
sys.path.pop(0)
main()
"""


def _has_legacy_checkout(checkout):
    try:
        return (checkout / "risegym" / "__init__.py").is_file()
    except OSError:
        return False


class SimulatorRuntime:
    """Resolve the worker interpreter without importing simulator packages here."""

    def __init__(self, repository, executable=None, *, checkout=None):
        self.repository = Path(repository).absolute()
        self.requested = executable if executable is not None else os.environ.get("RISEGYM_SIM_PYTHON")
        requested_checkout = checkout if checkout is not None else os.environ.get("RISEGYM_SIM_CHECKOUT")
        if requested_checkout is not None:
            self.checkout = Path(os.path.expanduser(requested_checkout)).absolute()
        elif _has_legacy_checkout(self.repository):
            self.checkout = self.repository
        else:
            self.checkout = self.repository / ".risegym" / "legacy-replay"
        self.python = None
        self._lock = Lock()

    def describe(self):
        with self._lock:
            if self.python is not None:
                return {"python": self.python, "error": None}
            if not _has_legacy_checkout(self.checkout):
                error = f"No legacy RiseGym package was found at {str(self.checkout)!r}."
                return {"python": None, "error": f"{error} {_CHECKOUT_HELP}"}

            candidates = [self.requested] if self.requested is not None else self._default_candidates()
            error = "No simulator Python was found."
            seen = set()
            for candidate in candidates:
                found = shutil.which(os.path.expanduser(candidate))
                if found is None:
                    if self.requested is not None:
                        error = f"Simulator Python is not executable at {candidate!r}."
                    continue
                # Resolving venv symlinks would select the base Python instead.
                absolute = os.path.abspath(found)
                if absolute in seen:
                    continue
                seen.add(absolute)
                try:
                    probe = subprocess.run(
                        [absolute, "-c", _RUNTIME_PROBE],
                        cwd=self.checkout,
                        env=self.worker_env(),
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        errors="replace",
                        timeout=5,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    if self.requested is not None:
                        error = f"Couldn’t check simulator Python at {absolute!r}."
                    continue
                if probe.returncode == 0:
                    self.python = absolute
                    return {"python": self.python, "error": None}
                if self.requested is not None:
                    reason = probe.stderr.strip().splitlines()
                    error = f"Simulator Python at {absolute!r} is unavailable."
                    if reason:
                        error += f" {reason[-1]}"
            return {"python": None, "error": f"{error} {_SETUP_HELP}"}

    def _default_candidates(self):
        active_environments = (os.environ.get("VIRTUAL_ENV"), os.environ.get("CONDA_PREFIX"))
        return [
            str(self.checkout / ".risegym" / "sim-python"),
            str(self.repository / ".risegym" / "sim-python"),
            *(str(Path(prefix) / "bin" / "python") for prefix in active_environments if prefix),
            sys.executable,
            str(self.checkout / ".venv" / "bin" / "python"),
        ]

    @staticmethod
    def worker_env():
        environment = os.environ.copy()
        # A PYTHONPATH from another environment can shadow the worker's packages.
        environment.pop("PYTHONPATH", None)
        return environment

    def launch(self, _worker, arguments):
        from tools.replay_sim import LiveError

        runtime = self.describe()
        if runtime["error"]:
            raise LiveError(503, runtime["error"])
        connection, profile, seed, control_mode = arguments
        descriptor = connection.fileno()
        # Load our tools package while keeping the legacy checkout as the source of risegym.
        dashboard_root = Path(__file__).resolve().parents[1]
        command = [
            runtime["python"], "-c", _WORKER_BOOTSTRAP, str(dashboard_root), str(descriptor),
            profile, str(seed), control_mode,
        ]
        return SimulatorProcess(command, descriptor, self.checkout, self.worker_env())


class SimulatorProcess:
    """Expose the LiveManager process operations for a different Python binary."""

    def __init__(self, command, descriptor, directory, environment):
        self.command = command
        self.descriptor = descriptor
        self.directory = directory
        self.environment = environment
        self.process = None

    def start(self):
        self.process = subprocess.Popen(
            self.command,
            cwd=self.directory,
            env=self.environment,
            stdin=subprocess.DEVNULL,
            pass_fds=(self.descriptor,),
            start_new_session=True,
        )

    def is_alive(self):
        return self.exitcode is None

    @property
    def exitcode(self):
        return self.process.poll()

    def join(self, timeout=None):
        try:
            self.process.wait(timeout)
        except subprocess.TimeoutExpired:
            pass

    def terminate(self):
        self.process.terminate()

    def kill(self):
        self.process.kill()

    def close(self):
        self.process = None


def main():
    from tools.replay_sim import _run_worker

    parser = argparse.ArgumentParser(description="Internal RiseGym live simulation worker.")
    parser.add_argument("descriptor", type=int)
    parser.add_argument("profile")
    parser.add_argument("seed", type=int)
    parser.add_argument("control_mode")
    args = parser.parse_args()
    _run_worker(Connection(args.descriptor), args.profile, args.seed, args.control_mode)


if __name__ == "__main__":
    main()
