from multiprocessing import Pipe
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.replay_runtime import SimulatorProcess, SimulatorRuntime


class SimulatorRuntimeTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repository = Path(temporary.name)

    def executable(self, relative_path):
        path = self.repository / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)
        return str(path)

    def test_explicit_interpreter_beats_environment_and_repository_wrapper(self):
        explicit = self.executable("explicit-python")
        from_env = self.executable("environment-python")
        self.executable(".risegym/sim-python")
        with patch.dict(os.environ, {"RISEGYM_SIM_PYTHON": from_env}):
            self.assertEqual(SimulatorRuntime(self.repository, explicit).describe(), {"python": explicit, "error": None})
            self.assertEqual(SimulatorRuntime(self.repository).describe(), {"python": from_env, "error": None})
            invalid = SimulatorRuntime(self.repository, str(self.repository / "missing")).describe()
        self.assertIsNone(invalid["python"])
        self.assertIn("not executable", invalid["error"])

    def test_repository_wrapper_beats_current_python_and_preserves_symlink_path(self):
        target = self.executable("actual-python")
        wrapper = self.repository / ".risegym" / "sim-python"
        wrapper.parent.mkdir()
        wrapper.symlink_to(target)
        with patch.dict(os.environ, clear=True):
            self.assertEqual(SimulatorRuntime(self.repository).describe(), {"python": str(wrapper), "error": None})

    def test_subprocess_can_exchange_messages_on_inherited_connection(self):
        host, child = Pipe()
        descriptor = child.fileno()
        code = "from multiprocessing.connection import Connection; import sys; c=Connection(int(sys.argv[1])); c.send(c.recv()); c.close()"
        process = SimulatorProcess(
            [sys.executable, "-c", code, str(descriptor)], descriptor, self.repository, SimulatorRuntime.worker_env()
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
