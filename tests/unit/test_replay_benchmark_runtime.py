import os
import sys
from multiprocessing import Pipe
from pathlib import Path
from textwrap import dedent

from tools.replay_benchmark_runtime import BenchmarkRuntime


def _benchmark_worker(tmp_path):
    for package in ("numpy", "pybullet", "yaml", "PIL"):
        (tmp_path / f"{package}.py").touch()
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "__init__.py").touch()
    worker = tools / "replay_benchmarks.py"
    worker.write_text(
        dedent("""\
        import json
        import os
        import sys
        from multiprocessing.connection import Connection

        if sys.argv[1:] == ["--profiles"]:
            print(json.dumps([{"id": "benchmark", "tasks": [{"id": "cube"}]}]))
        else:
            with Connection(int(sys.argv[1])) as connection:
                connection.send((os.getcwd(), os.environ.get("PYTHONPATH"), sys.argv[2:]))
        """)
    )
    return worker


def test_benchmark_runtime_uses_repository_venv_and_launches_from_repository(tmp_path, monkeypatch):
    worker = _benchmark_worker(tmp_path)
    python = tmp_path / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    monkeypatch.delenv("ALPHA_GYM_BENCHMARK_PYTHON", raising=False)
    monkeypatch.setenv("PYTHONPATH", os.fspath(tmp_path / "wrong-packages"))
    runtime = BenchmarkRuntime(tmp_path)

    assert runtime.describe() == {"python": str(python), "error": None}
    assert runtime.profiles() == [{"id": "benchmark", "tasks": [{"id": "cube"}]}]

    host, child = Pipe()
    with host, child:
        process = runtime.launch(None, (child, "benchmark", 7, "ee", "cube"))
        process.start()
        child.close()
        try:
            assert host.poll(5)
            directory, pythonpath, arguments = host.recv()
            assert Path(directory).resolve() == tmp_path.resolve()
            assert pythonpath is None
            assert arguments == ["benchmark", "7", "ee", "cube"]
        finally:
            process.join(2)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()

    worker.unlink()
    assert runtime.profiles() == [{"id": "benchmark", "tasks": [{"id": "cube"}]}]


def test_benchmark_python_flag_beats_environment_and_reports_profile_failure(tmp_path, monkeypatch):
    worker = _benchmark_worker(tmp_path)
    missing = tmp_path / "missing-python"
    monkeypatch.setenv("ALPHA_GYM_BENCHMARK_PYTHON", str(missing))

    configured = BenchmarkRuntime(tmp_path)
    status = configured.describe()
    assert status["python"] is None
    assert str(missing) in status["error"]
    assert configured.profiles() == []

    explicit = BenchmarkRuntime(tmp_path, sys.executable)
    source = worker.read_text()
    worker.write_text("print('not JSON')\n")
    status = explicit.describe()
    assert status["python"] is None
    assert "invalid profile JSON" in status["error"]
    assert explicit.profiles() == []

    worker.write_text(source)
    assert explicit.describe() == {"python": os.path.abspath(sys.executable), "error": None}
