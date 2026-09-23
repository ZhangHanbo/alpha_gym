"""Fail-closed dependency and asset preflight for causal dual Franka."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    checks = {}
    failures = []
    for package, expected in (("pybullet", "3.2.7"), ("numpy", None), ("imageio", None)):
        try:
            version = importlib.metadata.version(package)
            checks[f"package:{package}"] = version
            if expected is not None and version != expected:
                failures.append(f"{package}=={expected} required, found {version}")
        except importlib.metadata.PackageNotFoundError:
            failures.append(f"missing package: {package}")
    try:
        import pybullet_data

        urdf = Path(pybullet_data.getDataPath()) / "franka_panda" / "panda.urdf"
        checks["panda_urdf"] = str(urdf)
        checks["panda_urdf_sha256"] = hashlib.sha256(urdf.read_bytes()).hexdigest()
    except Exception as exc:  # noqa: BLE001
        failures.append(f"Panda URDF unavailable: {exc}")
    try:
        from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv, make_scene_spec

        with CausalDualFrankaEnv(scene=make_scene_spec(0)) as env:
            env.reset()
            checks["robots"] = list(env.robot_names)
            checks["constraints"] = env.world.p.getNumConstraints(physicsClientId=env.world.client)
            if checks["robots"] != ["left", "right"] or checks["constraints"] != 2:
                failures.append("runtime topology mismatch")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"runtime construction failed: {exc}")
    payload = {"passed": not failures, "checks": checks, "failures": failures}
    print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json else payload)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
