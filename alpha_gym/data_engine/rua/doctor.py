"""Check one installed runtime without starting a simulation or reading a scene."""

from __future__ import annotations

import json
import os
import re
import sys
import sysconfig
from importlib import import_module
from importlib.metadata import distributions, version
from pathlib import Path

import numpy as np

import alpha_gym

from ..tasks.upstream import summary


def verify_dependencies(lock):
    """Compare the venv itself with the lock, excluding the separately verified app and simulator sources."""

    def pin(name, ver):
        return re.sub(r"[-_.]+", "-", name.lower()) + "==" + ver

    expected = sorted(pin(*line.split("==", 1)) for line in lock.read_text().splitlines() if line.strip())
    paths = sorted({sysconfig.get_path(k) for k in ("purelib", "platlib")})
    actual = sorted(pin(d.metadata["Name"], d.version) for d in distributions(path=paths))
    if expected != actual:
        raise ValueError(f"Installed packages differ from {lock}. Rebuild the affected environment.")
    return len(actual)


def behavior_admission(managed):
    """Keep local checks available when a remote operator prerequisite is missing."""
    from alpha_gym.remote.managed import ManagedWorkers

    try:
        with ManagedWorkers(
            managed, Path(alpha_gym.__file__).resolve().parents[1], tunnel_factory=None
        ) as worker:
            details = worker.probe_behavior()
        free = details["available_gpu_mib"]
        minimum = details["minimum_gpu_mib"]
        if (
            details["simulator_started"] is not False
            or type(free) is not int
            or type(minimum) is not int
            or not 0 <= minimum <= free
        ):
            raise ValueError("Invalid managed worker admission receipt")
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        return dict(ready=False, error_type=type(exc).__name__, reason=str(exc)[:512])
    return dict(ready=True, available_gpu_mib=free, minimum_gpu_mib=minimum, simulator_started=False)


def check_storage():
    """Probe the storage dependencies in the interpreter that will collect or train."""
    from tempfile import TemporaryDirectory

    from PIL import features

    from ..recording.depth import decode_observation, encode_observation
    from ..recording.records import read_records, write_records
    from ..recording.rgb import RGBBlock

    if not features.check("webp"):
        raise RuntimeError("Pillow needs WebP support to read the standard RUA RGB blocks")
    pixels = np.arange(2 * 8 * 8 * 3, dtype=np.uint8).reshape(2, 8, 8, 3)
    rgb = RGBBlock(pixels.shape)
    if not np.array_equal(pixels, rgb.decode(rgb.encode(pixels))):
        raise RuntimeError("RGB block roundtrip failed")
    depth = np.arange(64, dtype=np.float32).reshape(8, 8)
    raw = encode_observation({"probe": dict(depth=depth, intrinsics=np.eye(3), extrinsics=np.eye(4))})
    if decode_observation(raw)["probe/depth"].tobytes() != depth.tobytes():
        raise RuntimeError("Depth block roundtrip failed")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "probe.ruat"
        record = {"step": 0, "value": 1 + 2**-52}
        with write_records(path) as append:
            append(record)
        if list(read_records(path)) != [record]:
            raise RuntimeError("Private record roundtrip failed")
    return dict(rgb=rgb.codec_id, webp=features.version("webp"), depth="AGD1", private="RUT1")


def inspect(name, lock=None, managed=None):
    report: dict[str, object] = {
        "package": str(Path(alpha_gym.__file__).resolve().parent),
        "python": sys.version.split()[0],
        "dependencies": {
            n: version(n)
            for n in ("numpy", "pyarrow", "zarr", "numcodecs", "scipy", "websockets", "pillow", "msgpack")
        },
    }
    if lock is not None:
        report["locked_packages"] = verify_dependencies(Path(lock))
    if managed:
        report["behavior_admission"] = behavior_admission(managed)
    report["storage"] = check_storage()
    if name == "host":
        report["catalog"] = summary()
        report["remote"] = version("grpcio")
    elif name in ("libero_classic", "libero_pro"):
        from ..privileged.libero import _archives
        from ..tasks.protection import _peer_tables

        peer = "libero_pro" if name == "libero_classic" else "libero_classic"
        peer_root = os.environ[f"ALPHA_GYM_{peer.upper()}_ROOT"]
        checked = sum(map(len, _archives(name))) + sum(map(len, _peer_tables(peer, peer_root)))
        if checked != 14500:
            raise ValueError("Incomplete protected scene inventory")
        report["protected_states"] = checked
        report["mujoco"] = version("mujoco")
    elif name == "robocasa365":
        runtime = import_module("alpha_gym.benchmarks.robocasa365.adapter").runtime_identity()
        report.update(runtime)
    else:
        raise ValueError("Unknown runtime")
    return report


if __name__ == "__main__":
    print(json.dumps(inspect(*sys.argv[1:])))
