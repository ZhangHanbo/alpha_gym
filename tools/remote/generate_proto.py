"""Generate the RemoteSim Python bindings while preserving the v1 descriptor."""

from pathlib import Path
from tempfile import TemporaryDirectory

from grpc_tools import protoc


def main() -> None:
    source = Path(__file__).resolve().parents[2] / "alpha_gym" / "remote"
    # Keep the protobuf file identity used by the previously distributed SDK.
    descriptor_dir = "alpha_gym_remote"
    replacements = {
        "remote_sim_pb2.py": {
            "'alpha_gym_remote.remote_sim_pb2'": "__name__",
        },
        "remote_sim_pb2_grpc.py": {
            "from alpha_gym_remote import remote_sim_pb2": "from . import remote_sim_pb2",
            "alpha_gym_remote/remote_sim_pb2_grpc.py": "alpha_gym/remote/remote_sim_pb2_grpc.py",
        },
    }
    with TemporaryDirectory() as directory:
        result = protoc.main(
            [
                "protoc",
                f"-I{descriptor_dir}={source}",
                f"--python_out={directory}",
                f"--pyi_out={directory}",
                f"--grpc_python_out={directory}",
                str(source / "remote_sim.proto"),
            ]
        )
        if result:
            raise SystemExit(result)
        for filename in ("remote_sim_pb2.py", "remote_sim_pb2.pyi", "remote_sim_pb2_grpc.py"):
            generated = (Path(directory) / descriptor_dir / filename).read_text(encoding="utf-8")
            for old, new in replacements.get(filename, {}).items():
                if generated.count(old) != 1:
                    raise RuntimeError(f"Unexpected generated import or module name in {filename}")
                generated = generated.replace(old, new, 1)
            target = source / filename
            if not target.exists() or target.read_text(encoding="utf-8") != generated:
                target.write_text(generated, encoding="utf-8")


if __name__ == "__main__":
    main()
