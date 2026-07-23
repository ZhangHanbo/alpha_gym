"""Real-robot deployment shims.

Each embodiment exposes a `RealAdapter` subclass that loads a sim-trained
policy and steps the real robot driver. Hardware control is intentionally
NOT executed by an LLM agent — the deploy script is dry-run only and prints
planned actions. A human runs the actual hardware.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np


@dataclass
class RealAdapter:
    """Sim-trained policy ↔ real driver bridge (no hardware contact)."""

    embodiment_name: str
    driver_module: str          # e.g. "franka_polymetis", "leap_hand_sdk"
    policy_ckpt: Path
    dry_run: bool = True

    def load_policy(self) -> Any:
        if not self.policy_ckpt.exists():
            raise FileNotFoundError(f"policy ckpt missing: {self.policy_ckpt}")
        # Real adapters import torch lazily; we don't import it here.
        return None  # placeholder — concrete loading is per-policy

    def step_planned(self, obs: dict) -> np.ndarray:
        """Compute a planned action; in dry-run mode, do not send to hardware."""
        # Stub: in a full impl, run the policy on `obs` and return action.
        return np.zeros(7, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-robot deploy (dry-run only).")
    parser.add_argument("--robot", choices=["franka", "leap", "stretch"], required=True)
    parser.add_argument("--policy", type=Path, required=True, help="path to policy checkpoint")
    parser.add_argument("--dry-run", action="store_true", default=True,
                        help="print planned actions; never send to hardware")
    args = parser.parse_args()

    if not args.dry_run:
        raise RuntimeError(
            "non-dry-run execution is reserved for the human operator; "
            "agents must always pass --dry-run."
        )

    driver = {"franka": "franka_polymetis", "leap": "leap_hand_sdk", "stretch": "stretch_body"}[args.robot]
    adapter = RealAdapter(
        embodiment_name=args.robot,
        driver_module=driver,
        policy_ckpt=args.policy,
        dry_run=True,
    )
    adapter.load_policy()
    obs: dict = {"qpos": np.zeros(7), "rgb": np.zeros((240, 320, 3), dtype=np.uint8)}
    action = adapter.step_planned(obs)
    print(f"[dry-run] robot={args.robot} driver={driver} action={action.tolist()}")


if __name__ == "__main__":
    main()
