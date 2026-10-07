"""Frozen-protocol evaluation, separate from oracle dataset generation.

The historical test_* population is development regression data. Fresh scene
seeds below measure physical robustness of a privileged expert, not language,
vision or learned-policy generalization. Results are never retried or filtered.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any, Protocol

from alpha_gym.benchmarks.causal_dual_franka.env import CausalDualFrankaEnv
from alpha_gym.benchmarks.causal_dual_franka.expert import ClosedLoopDualFrankaExpert
from alpha_gym.benchmarks.causal_dual_franka.programs import MoveBlockTask, make_cross_table_task
from alpha_gym.benchmarks.causal_dual_franka.scene import make_scene_spec
from alpha_gym.benchmarks.causal_dual_franka_composition.format import (
    atomic_write_json,
    canonical_json_sha256,
)
from alpha_gym.simulations.controllers import JOINT_POSITION, JOINT_VELOCITY
from alpha_gym.simulations.pybullet.config import DualFrankaConfig
from alpha_gym.simulations.runtime_v2 import ActionCommand


class Policy(Protocol):
    def act(self, observation: dict[str, Any]) -> ActionCommand: ...


def evaluate_policy(
    env: CausalDualFrankaEnv, task: MoveBlockTask, policy: Policy, *, action_contract: str
) -> dict[str, Any]:
    """Only images, proprioception and instruction cross the policy boundary.

    The callable is trusted code, not a security sandbox. No teacher history,
    ProgramSpec, object state or expert recovery is supplied by this runner.
    """
    if action_contract not in (JOINT_POSITION, JOINT_VELOCITY):
        raise ValueError("select one explicit position or velocity actuator contract")
    env.reset(options={"task": task})
    while True:
        observation = env.observation(render=True)["policy"]
        command = policy.act(observation)
        if command.contract != action_contract:
            raise ValueError("policy changed the frozen action contract")
        result = env.step(command)
        if result.terminated or result.truncated:
            return {
                "role": "policy",
                "success": bool(result.info["success"]),
                "terminated": result.terminated,
                "truncated": result.truncated,
                "control_steps": env.world.control_step,
                "safety_violation": result.info["safety_violation"],
            }


def implementation_digest(root: Path) -> str:
    digest = hashlib.sha256()
    paths = sorted((root / "alpha_gym").rglob("*.py"))
    if not paths:
        raise ValueError("source root contains no alpha_gym implementation")
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def engine_identity() -> dict[str, str]:
    import pybullet_data

    model = Path(pybullet_data.getDataPath()) / "franka_panda" / "panda.urdf"
    return {
        "pybullet": version("pybullet"),
        "numpy": version("numpy"),
        "panda_urdf_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
    }


def freeze_protocol(root: Path, path: Path, *, seeds: list[int], horizon: int = 1600) -> dict:
    if path.exists():
        raise FileExistsError("a frozen protocol cannot be overwritten")
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("predeclare a nonempty list of distinct scene seeds")
    config = DualFrankaConfig(max_control_steps=horizon)
    protocol = {
        "schema_version": 1,
        "role": "fresh_seed_oracle_physics",
        "does_not_measure": ["language understanding", "visual generalization", "learned policy"],
        "historical_test_role": "development_regression",
        "implementation_sha256": implementation_digest(root),
        "engine": engine_identity(),
        "config": asdict(config),
        "cases": [
            {"seed": s, "direction": direction}
            for s in seeds
            for direction in ("left_to_right", "right_to_left")
        ],
        "attempts_per_case": 1,
        "handover_strategy": "table",
    }
    protocol["protocol_sha256"] = canonical_json_sha256(protocol)
    atomic_write_json(path, protocol)
    return protocol


def run_frozen_protocol(root: Path, path: Path, output: Path) -> dict:
    protocol = json.loads(path.read_text())
    expected = protocol.pop("protocol_sha256")
    if expected != canonical_json_sha256(protocol):
        raise ValueError("frozen protocol has been modified")
    if implementation_digest(root) != protocol["implementation_sha256"]:
        raise ValueError("implementation changed after freeze; previous holdout becomes development data")
    if protocol["engine"] != engine_identity():
        raise ValueError("engine or robot model changed after freeze")
    if output.exists():
        raise FileExistsError("evaluation results cannot be overwritten or selectively retried")
    from alpha_gym.simulations.pybullet.config import PhysicsConfig

    config_data = dict(protocol["config"])
    config_data["physics"] = PhysicsConfig(**config_data["physics"])
    result = {"protocol_sha256": expected, "role": protocol["role"], "cases": [], "complete": False}
    atomic_write_json(output, result)
    for case in protocol["cases"]:
        row = {**case, "success": False}
        try:
            scene = make_scene_spec(case["seed"])
            with CausalDualFrankaEnv(scene=scene, config=DualFrankaConfig(**config_data)) as env:
                env.reset()
                task = make_cross_table_task(scene, direction=case["direction"])
                expert = ClosedLoopDualFrankaExpert(env, handover_strategy=protocol["handover_strategy"])
                outcome = expert.run(task)
                row.update(asdict(outcome))
                row["minimum_forbidden_distance_m"] = env.minimum_forbidden_distance_m
        except Exception as error:
            row.update(error_type=type(error).__name__, error=str(error))
        result["cases"].append(row)
        atomic_write_json(output, result)
    result.update(
        complete=True,
        successes=sum(bool(r["success"]) for r in result["cases"]),
        attempts=len(result["cases"]),
    )
    atomic_write_json(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "run"))
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    if args.operation == "freeze":
        freeze_protocol(args.root, args.protocol, seeds=args.seeds or [])
    else:
        if args.output is None:
            parser.error("--output is required for run")
        print(json.dumps(run_frozen_protocol(args.root, args.protocol, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
