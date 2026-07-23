"""LIBERO-100 long-horizon language-conditioned tasks.

LIBERO-100 is the 100-task downstream benchmark in LIBERO. We expose it as
a parametrized family: one TaskSpec per BDDL file shipped under
``third_party/LIBERO/libero/libero/bddl_files/``.

Each registered task_id has the form:
    long_horizon.libero_100_<index>      (00-99)

For M6 we register a curated 10-task subset so the eval matrix runs in
under a minute. M7 unlocks all 100 via the same loader function.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from alpha_gym.benchmarks import register
from alpha_gym.benchmarks._spec import ResetSpec, SuccessSpec, TaskSpec

_LIBERO_BDDL_ROOT = (
    Path(__file__).resolve().parents[3]
    / "third_party" / "LIBERO" / "libero" / "libero" / "bddl_files" / "libero_100"
)


def _curated_subset() -> List[str]:
    """Top-10 representative tasks. Falls back to a literal list if the
    BDDL directory is not yet populated (e.g. fresh clone)."""
    if _LIBERO_BDDL_ROOT.exists():
        bddl = sorted(_LIBERO_BDDL_ROOT.glob("*.bddl"))
        if bddl:
            return [p.stem for p in bddl[:10]]
    # Fallback names so the registry still loads even without the submodule.
    return [f"placeholder_libero_100_{i:02d}" for i in range(10)]


def _register_one(idx: int, bddl_name: str) -> None:
    spec = TaskSpec(
        task_id=f"long_horizon.libero_100_{idx:02d}",
        direction="long_horizon",
        embodiment_name="franka",
        sim_backend="maniskill",  # nominal; LIBERO uses robosuite, fallback noted
        sim_kwargs={
            "env_id": "PickCube-v1",          # smoke fallback until LIBERO-on-MS
            "control_mode": "pd_ee_delta_pose",
            "obs_mode": "rgb+depth+state",
        },
        asset_uris=("panda_v2_urdf",),
        reset=ResetSpec(seed=0),
        success=SuccessSpec(name="all_subtasks_completed",
                            extras={"n_subtasks": 4}),
        horizon=600,
        tier="long_horizon",
        contact_richness="sparse",
        prehensile="prehensile",
        language_conditioned="free_form",
        mobile_base="fixed",
        bimanual="single_arm",
        generalization_axes=("instruction", "object", "scene"),
        subtask_labels=("approach", "grasp", "transport", "place"),
        metadata={
            "bddl_name": bddl_name,
            "upstream": "third_party/LIBERO",
            "implementation_status": "spec_only",
            "blocker": "LIBERO-on-ManiSkill or robosuite-via-LIBERO loader",
        },
    )
    register(spec)


for i, name in enumerate(_curated_subset()):
    _register_one(i, name)
