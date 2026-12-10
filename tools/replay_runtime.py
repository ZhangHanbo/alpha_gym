"""Find a simulator Python and launch the packaged or an explicit legacy worker."""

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
legacy = sys.argv[1] == 'tools.replay_runtime'
package = 'risegym' if legacy else 'alpha_gym'
packages = (package, 'gymnasium', 'mani_skill', 'numpy', 'PIL', 'sapien', 'torch', 'pytorch_kinematics')
missing = [name for name in packages if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit('Missing simulator packages: ' + ', '.join(missing) + '.')
if not legacy:
    try:
        worker = importlib.util.find_spec(sys.argv[1])
    except ModuleNotFoundError:
        worker = None
    if worker is None:
        raise SystemExit('The installed alpha_gym does not contain the live replay worker.')
"""
_NATIVE_WORKER = "alpha_gym.simulations.maniskill_replay.worker"
_SETUP_HELP = (
    "Install this checkout with python -m pip install -e '.[maniskill-replay]' "
    "or install its wheel with the maniskill-replay extra. "
    "Set --sim-python or RISEGYM_SIM_PYTHON to that Python environment."
)
_LEGACY_SETUP_HELP = (
    "Set --sim-python or RISEGYM_SIM_PYTHON to a Python environment with the legacy RiseGym "
    "dependencies, including ManiSkill, Pillow and pytorch-kinematics."
)
_CHECKOUT_HELP = "Set --sim-checkout or RISEGYM_SIM_CHECKOUT to the legacy RiseGym replay checkout."
_WORKER_BOOTSTRAP = """
import sys

dashboard_root = sys.argv.pop(1)
sys.path.insert(0, dashboard_root)
from tools.replay_runtime import main
sys.path.pop(0)
sys.path.insert(1, dashboard_root)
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
        self.legacy = requested_checkout is not None
        if self.legacy:
            self.checkout = Path(os.path.expanduser(requested_checkout)).absolute()
        else:
            self.checkout = self.repository
        self.worker_module = "tools.replay_runtime" if self.legacy else _NATIVE_WORKER
        self.python = None
        self._lock = Lock()

    def describe(self):
        with self._lock:
            if self.python is not None:
                return {"python": self.python, "error": None}
            if self.legacy and not _has_legacy_checkout(self.checkout):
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
                        [absolute, "-c", _RUNTIME_PROBE, self.worker_module],
                        cwd=self.checkout,
                        env=self.worker_env(),
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        errors="replace",
                        timeout=5,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    error = f"Couldn’t check simulator Python at {absolute!r}."
                    continue
                if probe.returncode == 0:
                    self.python = absolute
                    return {"python": self.python, "error": None}
                reason = probe.stderr.strip().splitlines()
                error = f"Simulator Python at {absolute!r} is unavailable."
                if reason:
                    error += f" {reason[-1]}"
            help_text = _LEGACY_SETUP_HELP if self.legacy else _SETUP_HELP
            return {"python": None, "error": f"{error} {help_text}"}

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
        if self.legacy:
            # Load our tools package while keeping the legacy checkout as the source of risegym.
            dashboard_root = Path(__file__).resolve().parents[1]
            worker = ["-c", _WORKER_BOOTSTRAP, str(dashboard_root)]
        else:
            worker = ["-m", self.worker_module]
        command = [runtime["python"], *worker, str(descriptor), profile, str(seed), control_mode]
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

    parser = argparse.ArgumentParser(description="Internal Alpha Gym live simulation worker.")
    parser.add_argument("descriptor", type=int)
    parser.add_argument("profile")
    parser.add_argument("seed", type=int)
    parser.add_argument("control_mode")
    args = parser.parse_args()
    _run_worker(Connection(args.descriptor), args.profile, args.seed, args.control_mode, legacy=True)


if __name__ == "__main__":
    main()
