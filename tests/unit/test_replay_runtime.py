import os
import shlex
import shutil
import sys
import unittest
from multiprocessing import Pipe
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tools import replay_runtime
from tools.replay_runtime import SimulatorProcess, SimulatorRuntime


class SimulatorRuntimeTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repository = Path(temporary.name)

    def legacy_checkout(self, path):
        package = path / "risegym" / "__init__.py"
        package.parent.mkdir(parents=True, exist_ok=True)
        package.touch()

    def executable(self, relative_path):
        path = self.repository / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)
        return str(path)

    def isolated_python(self):
        executable = Path(self.executable("isolated-python"))
        executable.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -S "$@"\n')
        return str(executable)

    def native_checkout(self, *, missing_dependency=None, worker=True):
        package = self.repository / "alpha_gym" / "simulations" / "maniskill_replay"
        package.mkdir(parents=True)
        for directory in (package, package.parent, package.parent.parent):
            (directory / "__init__.py").touch()
        for name in ("gymnasium", "mani_skill", "numpy", "PIL", "sapien", "torch", "pytorch_kinematics"):
            if name != missing_dependency:
                (self.repository / f"{name}.py").touch()
        if worker:
            (package / "worker.py").write_text(
                "import os, sys\n"
                "from multiprocessing.connection import Connection\n"
                "with Connection(int(sys.argv[1])) as connection:\n"
                "    connection.send((os.getcwd(), sys.argv[2:], os.environ.get('PYTHONPATH')))\n"
                "    connection.send(connection.recv())\n"
            )

    def test_explicit_interpreter_beats_environment_and_repository_wrapper(self):
        explicit = self.executable("explicit-python")
        from_env = self.executable("environment-python")
        self.executable(".risegym/sim-python")
        with patch.dict(os.environ, {"RISEGYM_SIM_PYTHON": from_env}, clear=True):
            self.assertEqual(
                SimulatorRuntime(self.repository, explicit).describe(),
                {"python": explicit, "error": None},
            )
            self.assertEqual(
                SimulatorRuntime(self.repository).describe(),
                {"python": from_env, "error": None},
            )
            invalid = SimulatorRuntime(self.repository, str(self.repository / "missing")).describe()
        self.assertIsNone(invalid["python"])
        self.assertIn("not executable", invalid["error"])

    def test_repository_wrapper_beats_current_python_and_preserves_symlink_path(self):
        target = self.executable("actual-python")
        wrapper = self.repository / ".risegym" / "sim-python"
        wrapper.parent.mkdir()
        wrapper.symlink_to(target)
        with patch.dict(os.environ, clear=True):
            self.assertEqual(
                SimulatorRuntime(self.repository).describe(),
                {"python": str(wrapper), "error": None},
            )

    def test_default_uses_current_checkout_even_when_legacy_checkout_exists(self):
        checkout = self.repository / ".risegym" / "legacy-replay"
        self.legacy_checkout(checkout)
        wrapper = self.executable(".risegym/sim-python")
        with patch.dict(os.environ, clear=True):
            runtime = SimulatorRuntime(self.repository)
            self.assertEqual(runtime.checkout, self.repository)
            self.assertEqual(runtime.describe(), {"python": wrapper, "error": None})

    def test_native_worker_launches_from_current_checkout_and_exchanges_commands(self):
        self.native_checkout()
        executable = self.isolated_python()
        with patch.dict(os.environ, {"PYTHONPATH": "/unrelated-environment"}, clear=True):
            runtime = SimulatorRuntime(self.repository, executable)
            self.assertEqual(runtime.describe(), {"python": executable, "error": None})
            host, child = Pipe()
            with host, child:
                process = runtime.launch(None, (child, "fetch", 123, "ee"))
                self.assertEqual(
                    process.command[1:3], ["-m", "alpha_gym.simulations.maniskill_replay.worker"]
                )
                process.start()
                child.close()
                try:
                    self.assertTrue(host.poll(5))
                    directory, arguments, pythonpath = host.recv()
                    self.assertEqual(Path(directory).resolve(), self.repository.resolve())
                    self.assertEqual(arguments, ["fetch", "123", "ee"])
                    self.assertIsNone(pythonpath)
                    command = {"action": "move", "ee": [0, 0, 1], "gripper": True}
                    host.send(command)
                    self.assertTrue(host.poll(5))
                    self.assertEqual(host.recv(), command)
                finally:
                    process.join(2)
                    if process.is_alive():
                        process.kill()
                        process.join()
                    process.close()

    def test_native_probe_requires_end_effector_dependency_and_explains_installation(self):
        self.native_checkout(missing_dependency="pytorch_kinematics")
        with patch.dict(os.environ, clear=True):
            runtime = SimulatorRuntime(self.repository, self.isolated_python()).describe()
        self.assertIsNone(runtime["python"])
        self.assertIn("Missing simulator packages: pytorch_kinematics.", runtime["error"])
        self.assertIn(".[maniskill-replay]", runtime["error"])
        self.assertIn("--sim-python", runtime["error"])

    def test_native_probe_rejects_package_without_replay_worker(self):
        self.native_checkout(worker=False)
        with patch.dict(os.environ, clear=True):
            runtime = SimulatorRuntime(self.repository, self.isolated_python()).describe()
        self.assertIsNone(runtime["python"])
        self.assertIn("does not contain the live replay worker", runtime["error"])

    def test_environment_checkout_explicitly_selects_legacy_runtime(self):
        checkout = self.repository / ".risegym" / "legacy-replay"
        self.legacy_checkout(checkout)
        executable = self.executable("legacy-python")
        with patch.dict(os.environ, {"RISEGYM_SIM_CHECKOUT": str(checkout)}, clear=True):
            runtime = SimulatorRuntime(self.repository, executable)
            self.assertEqual(runtime.checkout, checkout)
            self.assertTrue(runtime.legacy)
            self.assertEqual(runtime.describe(), {"python": executable, "error": None})

    def test_explicit_relative_checkout_launches_dashboard_worker_with_legacy_package(self):
        checkout = self.repository / "legacy checkout"
        self.legacy_checkout(checkout)
        for name in (
            "gymnasium",
            "mani_skill",
            "numpy",
            "PIL",
            "sapien",
            "torch",
            "pytorch_kinematics",
        ):
            (checkout / f"{name}.py").touch()
        legacy_tools = checkout / "tools"
        legacy_tools.mkdir()
        (legacy_tools / "__init__.py").touch()
        for module in ("replay_runtime", "replay_sim"):
            (legacy_tools / f"{module}.py").write_text("raise AssertionError('legacy replay code loaded')\n")

        dashboard_tools = self.repository / "tools"
        dashboard_tools.mkdir()
        (dashboard_tools / "__init__.py").touch()
        dashboard_runtime = dashboard_tools / "replay_runtime.py"
        shutil.copyfile(replay_runtime.__file__, dashboard_runtime)
        (dashboard_tools / "replay_sim.py").write_text(
            "import os\n"
            "import risegym\n"
            "\n"
            "def _run_worker(connection, profile, seed, control_mode, *, legacy):\n"
            "    assert legacy\n"
            "    with connection:\n"
            "        connection.send((os.getcwd(), risegym.__file__, profile, seed, control_mode))\n"
        )
        self.legacy_checkout(self.repository)
        dashboard_package = self.repository / "risegym" / "__init__.py"
        dashboard_package.write_text("raise AssertionError('wrong risegym loaded')\n")
        configured = {"RISEGYM_SIM_CHECKOUT": str(self.repository / "missing")}
        relative_checkout = os.path.relpath(checkout)
        with (
            patch.dict(os.environ, configured, clear=True),
            patch.object(
                replay_runtime,
                "__file__",
                str(dashboard_runtime),
            ),
        ):
            runtime = SimulatorRuntime(self.repository, sys.executable, checkout=relative_checkout)
            self.assertIn("RISEGYM_SIM_CHECKOUT", SimulatorRuntime(self.repository).describe()["error"])
            self.assertEqual(runtime.describe(), {"python": sys.executable, "error": None})
            host, child = Pipe()
            with host, child:
                process = runtime.launch(None, (child, "tabletop", 42, "ee"))
                process.start()
                child.close()
                try:
                    self.assertTrue(host.poll(5))
                    directory, package_file, profile, seed, control_mode = host.recv()
                    self.assertEqual(Path(directory).resolve(), checkout.resolve())
                    legacy_package = checkout / "risegym" / "__init__.py"
                    self.assertEqual(Path(package_file).resolve(), legacy_package.resolve())
                    self.assertEqual((profile, seed, control_mode), ("tabletop", 42, "ee"))
                finally:
                    process.join(2)
                    if process.is_alive():
                        process.kill()
                        process.join()
                    process.close()

    def test_subprocess_can_exchange_messages_on_inherited_connection(self):
        host, child = Pipe()
        descriptor = child.fileno()
        code = (
            "from multiprocessing.connection import Connection; import sys; "
            "c=Connection(int(sys.argv[1])); c.send(c.recv()); c.close()"
        )
        process = SimulatorProcess(
            [sys.executable, "-c", code, str(descriptor)],
            descriptor,
            self.repository,
            SimulatorRuntime.worker_env(),
        )
        with host, child:
            process.start()
            child.close()
            try:
                command = {"action": "ee", "axis": "x", "direction": -1}
                host.send(command)
                self.assertTrue(host.poll(5))
                self.assertEqual(host.recv(), command)
            finally:
                process.join(2)
                if process.is_alive():
                    process.kill()
                    process.join()
                process.close()
