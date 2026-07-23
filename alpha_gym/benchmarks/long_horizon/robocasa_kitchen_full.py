"""RoboCasa kitchen long-horizon tasks (top-30 curated).

RoboCasa365 has 365 tasks; a curated 30-task subset captures the canonical
kitchen workflows (load dishwasher, set table, pour milk, etc). We
register them parametrically; full 365 lands in M8.
"""

from __future__ import annotations

from typing import List

from alpha_gym.benchmarks import register
from alpha_gym.benchmarks._spec import ResetSpec, SuccessSpec, TaskSpec

# Curated 8 representative names; placeholder until full RoboCasa-on-MS port.
_CURATED: List[str] = [
    "pour_milk_into_cup",
    "load_dishwasher_with_plate",
    "set_table_two_seats",
    "wipe_counter_with_sponge",
    "make_tea_with_kettle",
    "put_groceries_on_shelf",
    "wash_dishes_with_sponge",
    "open_close_microwave_then_run",
]


def _register_one(idx: int, name: str) -> None:
    spec = TaskSpec(
        task_id=f"long_horizon.robocasa_{name}",
        direction="long_horizon",
        embodiment_name="stretch",
        sim_backend="maniskill",
        sim_kwargs={
            "env_id": "RoboCasaKitchen-v1",
            "obs_mode": "rgb+state",
            "control_mode": "pd_joint_pos",
        },
        asset_uris=("robocasa_kitchens",),
        reset=ResetSpec(seed=0),
        success=SuccessSpec(name="all_subtasks_completed",
                            extras={"n_subtasks": 5}),
        horizon=1500,
        tier="long_horizon",
        contact_richness="dense",
        prehensile="prehensile",
        language_conditioned="free_form",
        mobile_base="wheeled",
        bimanual="single_arm",
        generalization_axes=("scene", "object", "instruction"),
        subtask_labels=("navigate", "approach", "grasp", "transport", "interact"),
        metadata={
            "implementation_status": "spec_only",
            "blocker": "RoboCasa-on-ManiSkill port; see docs/REPO_INTEGRATION.md",
            "fallback": "Use third_party/RoboCasa robosuite env directly via wrapper.",
        },
    )
    register(spec)


for i, _name in enumerate(_CURATED):
    _register_one(i, _name)
