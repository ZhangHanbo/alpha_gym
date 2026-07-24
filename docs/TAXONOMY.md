# Task Taxonomy

alpha_gym tasks are classified along three orthogonal axes encoded as fields on
`alpha_gym.benchmarks.TaskSpec` (see `alpha_gym/benchmarks/_spec.py`).

## Axis A: research direction

Five direction packages (one Python sub-package per direction):

| direction | scope | primary upstream |
|---|---|---|
| `dexterous` | multi-finger grasping, in-hand reorientation, functional grasp | LEAP_Hand_Sim, ManiSkill (allegro), DexGraspNet |
| `object_centric` | tabletop pick/place, push, peg-in-hole, contact-rich | LIBERO, ManiSkill |
| `articulated` | doors / drawers / faucets / lids / handles | ManiSkill (PartNet-Mobility), DexArt |
| `mobile` | navigation + tabletop fusion (RoboCasa kitchens) | RoboCasa, stretch_mujoco |
| `long_horizon` | 4+ sub-skills, multi-room, language-conditioned | LIBERO-100, RoboCasa, CALVIN (deferred) |

## Axis B: horizon tier (`TaskSpec.tier`)

| tier | sub-skill count | typical horizon |
|---|---|---|
| `primitive` | 1 atomic skill | ≤200 steps |
| `composed` | 2–3 chained primitives | 200–600 |
| `long_horizon` | 4+ subtasks, often language-conditioned | 600–4000 |

Constraint: tasks with `direction=long_horizon` MUST also have `tier=long_horizon`. Enforced by `tests/unit/test_taxonomy_flags.py::test_long_horizon_tier_consistency`.

## Axis C: orthogonal flags

| field | values | meaning |
|---|---|---|
| `contact_richness` | `sparse \| dense \| force_critical` | how contact-driven the task is |
| `prehensile` | `prehensile \| non_prehensile \| mixed` | grasp-based vs. push/slide |
| `language_conditioned` | `none \| template \| free_form` | instruction grounding |
| `mobile_base` | `fixed \| wheeled \| legged` | base actuation |
| `bimanual` | `single_arm \| bimanual \| multi` | arm count |
| `generalization_axes` | subset of `{object, instance, scene, instruction, embodiment}` | which held-out splits this task ships |
| `subtask_labels` | tuple of strings | only meaningful for `long_horizon` tier |

The eval runner filters by these axes with comma-separated AND clauses — for example, `--filter "tier=long_horizon,mobile_base=wheeled"` selects mobile long-horizon tasks for a single-direction report. `implementation_status` is also filterable (`--filter "implementation_status=implemented"`).

## Filtering examples

```python
from alpha_gym.benchmarks import list_tasks, get
[t for t in list_tasks() if get(t).tier == "long_horizon"]
[t for t in list_tasks() if get(t).contact_richness == "force_critical"]
[t for t in list_tasks() if get(t).bimanual == "bimanual"]
```

## Adding a task

1. Pick a direction subpackage under `alpha_gym/benchmarks/<direction>/`.
2. Author a Python module that defines a `SPEC = TaskSpec(...)` and calls `register(SPEC)`.
3. Set the taxonomy flags accurately. Defaults are conservative (`tier=primitive`, `language_conditioned=none`, `mobile_base=fixed`, `bimanual=single_arm`); only set the ones that apply.
4. Add the import to the direction's `__init__.py`.
5. Nothing to add in tests — `tests/unit/test_task_specs.py` parametrizes over the ENTIRE registry, and `register()` rejects specs without an `implementation_status` label.

Refer to `alpha_gym/benchmarks/long_horizon/libero_100.py` for the most complete taxonomy example.
