"""Launch the installed server wheel and a separate SDK-only client environment."""

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

with tempfile.TemporaryDirectory() as folder:
    ready = Path(folder) / "ready.json"
    with (Path(folder) / "server.log").open("w") as log:
        server = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-m",
                "alpha_gym.remote.pybullet_server",
                "--port",
                "0",
                "--ready-file",
                str(ready),
                "--horizon",
                "3",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 60
            while not ready.exists():
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError((Path(folder) / "server.log").read_text())
                time.sleep(0.05)
            subprocess.run(
                [
                    sys.argv[1],
                    "-I",
                    str(Path(__file__).with_name("remote_wheel_smoke.py")),
                    json.loads(ready.read_text())["endpoint"],
                ],
                check=True,
            )
            assert server.wait(timeout=10) == 0
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait(timeout=10)
