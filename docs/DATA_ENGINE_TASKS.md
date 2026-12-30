# Training tasks, qualification and inspection

Use the Task Factory to choose training assets, reserve held-out parents and inspect the realized resets. A recipe describes an experiment. Its presence in the catalog alone says nothing about physical validity, teacher support or public policy success. These stages have separate evidence.

## Build a reproducible manifest

The catalog works without launching a simulator. Run this example from an Alpha Gym installation with the data engine dependencies.

```python
from pathlib import Path

from alpha_gym.data_engine.tasks import (
    generate_cases, generate_tasks, split_conflicts, validate_manifest,
)
from alpha_gym.data_engine.util import read, write

tasks = [
    *generate_tasks("libero_classic", ["libero_goal/0", "libero_goal/2"]),
    *generate_tasks("libero_pro", ["libero_goal_lan/2", "libero_goal_task/6"]),
]
manifest = generate_cases(tasks, scenes_per_task=32, holdout=["libero/goal/2"])
assert not split_conflicts(manifest["records"])
write(Path("cases.json"), manifest)
validate_manifest(read(Path("cases.json")))
```

Task IDs include the environment. The native ID is also accepted when the environment is explicit. Pass a family such as `"drawer"`, `"placement"` or `"composition"` to select multiple eligible tasks. With no filter the factory returns a small starter set. Use `"all"` to enumerate every registered recipe for one environment. Families are static catalog tags, not claims that the available tools can solve a task.

| Environment | Training recipes | Source |
|---|---:|---|
| `dual_franka` | 132 | Historical training programs only, 50 replicas per program |
| `libero_classic` | 134 | 130 seeded native tasks, three ordered compositions and one separate clearance layout |
| `libero_pro` | 163 | 160 seeded native tasks plus three ordered compositions |
| `robocasa365` | 266 | Pretrain300 after excluding Target50 and tasks without an upstream budget |
| `behavior_1k` | 100 | Actual per-task Train instance IDs, including one-based populations |

A valid manifest binds task recipes, references, native Case v2 records, ordinal assignments and the requested population. The loader reconstructs these values and checks the digest. Never hand-edit a role or replace a failed instance. Generate a new manifest and retain the earlier one as experimental history.

### Partition before search

The ten original pilots keep their v1 physical cases. Their first four ordinals give the 40-case regression set. New rows also have a task reference, recipe digest, parent, scene template, track and ordinal.

| Training ordinal | Role | Use |
|---|---|---|
| 0–3 | `pilot` | Regression |
| 4–7 | `search` | Program screening |
| 8–23 | `validation` | Paired comparison |
| 24–27 | `test_scene` | Frozen evaluation on other layouts of a seen task |
| 28 onward | `production` | Collection with a frozen program |

Pass `holdout=[...]` for `test_task` or `transfer=[...]` for `test_transfer`. Either list accepts full task references or parent IDs. Every ordinal of each reserved task inherits the reservation. The task and transfer reservations must be disjoint. For LIBERO, matching suite and index, linguistic variants and matching normalized instructions are grouped transitively across editions. In the example, parents 2 and 6 share a goal. The original pilots, the drawer-and-bowl development task `libero/goal/3` and their linked parents are ineligible for unseen-task status. Pretraining and evaluation history outside this project is unknown.

The factory never pads small populations by wrapping around. Check `shortfalls` for requested versus available counts. The radio pilot retains its legacy limit of 260 ordinals. Other BEHAVIOR tasks have 300. The generation cap for seeded tasks is 1,000. A short manifest may contain no production rows. Frozen official evaluations stay in the separate Benchmark catalog.

Use one manifest per study. Reservations are local to the manifest, with no global database of previous runs. Before admitting a new batch, combine the previous and proposed qualification records in `split_conflicts([*prior["records"], *current["records"]])`. Quarantine conflicts in canonical parent assignment, physical layout fingerprint or actual reset digest. The parent grouping cannot detect arbitrary paraphrases across unrelated suites. Independent physical checks still matter.

## Qualify on a native backend

Use the Python launcher for the selected backend. For LIBERO, set both `ALPHA_GYM_LIBERO_CLASSIC_ROOT` and `ALPHA_GYM_LIBERO_PRO_ROOT` to the pinned source trees containing `libero/libero/init_files`. Only the active simulator is imported. The peer edition is read from checksum-pinned initial-state archives. An audit without the peer tree can validate a local reset but cannot qualify a generated LIBERO collection for release.

```python
from pathlib import Path
from alpha_gym.data_engine.tasks import generate_cases, generate_tasks, qualify
from alpha_gym.data_engine.util import write

manifest = generate_cases(generate_tasks("libero_classic", "libero_goal/3"), 24)
report = qualify(manifest, limit=1)
write(Path("qualification.json"), report)
print(report["counts"], report["untested"], report["shortfalls"])
```

Qualification performs a reset, a hold action and another reset. It checks for a valid nonterminal initial observation, policy images, a protected-layout audit, no immediate success after the hold and a repeatable layout fingerprint. Exact full-state equality is reported separately as `exact_state_repeated`. Matching layout alone does not certify branching. Omit `limit` to test the entire manifest. Missing dependencies and rejected resets remain visible. For mixed simulation stacks, qualify per backend and audit the combined records. Only the Train radio worker currently supplies the private BEHAVIOR telemetry used here. Pass a managed worker profile via `managed=` when available.

For LIBERO the audit compares free-body planar positions against up to 14,500 saved states, with a 1 mm matching tolerance. RoboCasa uses eligible pretraining layouts and excludes protocol seeds. Franka is restricted to the historical train split. Each check has a different scope. See `scope`, `frozen_states_checked`, `cross_edition_checked`, `fingerprint` and `physical_digest` on the corresponding records.

### Supply evidence

Physical qualification alone grants `environment_valid`. Use the separate evidence mapping for the remaining flags. For a teacher run, the directory must contain `private/teacher/evaluation.json`, `plan.json` and the per-attempt action and receipt journals under `private/teacher/`.

```python
from pathlib import Path
from alpha_gym.data_engine.cases import validate
from alpha_gym.data_engine.privileged.evaluate import evaluate_teacher

row = manifest["records"][4]
directory = Path("teacher-run") / row["id"]
evaluate_teacher(validate(row), row=row, k=3, directory=directory)
report = qualify(manifest, limit=5, evidence={row["id"]: {"teacher": directory}})
print(report["records"][4]["teacher_solved"])
```

- `teacher_solved` requires replay of the successful teacher attempt on the same reset. Every step's private state digest, native success, termination and truncation must agree.
- `public_solved` requires a verified, successful, nonempty, public-only collection episode with a frozen program. Supply all episode directories under `evidence[case_id]["episodes"]`. Only the earliest supplied frozen collection attempt counts. A later successful retry cannot replace it. Evaluate RGB and RGB-D separately.
- `releasable` additionally checks trace quality, release roles, verifier evidence, split conflicts and applicable archive coverage. Dataset export has its own final gates.
- `verifier_valid` is inherited for native tasks. Generated tasks need a replayed physical solution plus independent labeled examples for that same task. The successful evidence must accompany a valid row, then applies to that task's other valid rows. Layout counts are reported independently for each role.

## Ordered tasks and verification

The first generated family binds the existing bowl, plate and cabinet roles in seeded LIBERO Goal 8 scenes. Select `libero_goal/8@open_top`, `@open_middle` or `@open_bottom` (Pro uses `libero_goal_swap/8`). The task requires opening that drawer before placing the bowl on the plate and keeping the drawer open. The underlying native placement predicate retains its normal termination behavior. This differs from native Goal 3, which asks for placement **inside** the drawer.

Classic also includes `libero_goal/8@open_middle_clear`. This training variant uses the same process and goal with a new layout recipe, `drawer_clear/v1`. The source task can put the plate directly below the extended drawer. The [scene generator](../alpha_gym/data_engine/tasks/scenes.py) moves the three sampling regions for the bowl, plate and cheese to leave space for a pull. The scene uses a temporary copy of the pinned BDDL file, checks its source hash and records the generated hash. The original recipe, its unsuccessful trials and all benchmark assets remain intact. The variant shares the Goal 8 parent and must follow its split.

Use the registered task record when opening a training scene. A bare native Case describes only the underlying task. The collection host, teacher, verifier and replay worker bind the record automatically. For direct use, call `bound = bind_task(env, row)` from `alpha_gym.data_engine.tasks` before `bound.reset()`.

The private wrapper checks the region's open state, bowl integrity, penetration and native placement at control boundaries. The process checker advances at most one required stage per observation. These checks cannot establish contact continuity within a physics substep. A generated recipe has no production authorization until qualified.

Supply `examples` alongside `teacher` under the same evidence ID. Each example is a sequence of boolean fact maps with keys `open(drawer)`, `native`, `intact(object)` and `safe`. Required labels are `reference`, `alternative`, `noop`, `reset`, `near_miss_1`, `near_miss_2`, `transient` and `penetration`. Only the first two must finish successfully. Use independently reviewed traces. Synthetic examples test the predicate logic but cannot establish physical reachability. The reference implementation and negative controls live in [the verifier tests](../tests/unit/test_task_factory.py).

New recipes are reviewed source changes in [the catalog](../alpha_gym/data_engine/tasks/catalog.py) and [bindings](../alpha_gym/data_engine/tasks/bindings.py). An arbitrary manifest cannot inject a simulator callback or replace an official success predicate.

## Inspect an offline run

Start `alpha-gym-dashboard --port 8000` with traces under `outputs/` and open [Data Engine](http://127.0.0.1:8000/#view=data-engine). Existing v1 NPZ data and v2 chunked Zarr frames work side by side.

1. Search by task, case, producer, toolset or `generated`. **Overview** shows the task source, role, episode result, latest unsuccessful tool receipt, observation profile and related attempts.
2. **Run throughput** counts sealed episodes with start and elapsed times over their shared wall-clock span. Parallel work overlaps. This includes failed sealed attempts and idle gaps. Use a verified release report to measure usable data yield.
3. **Tool calls** groups executed roots and internal calls by the original v2 decision. Compare the requested sequence with the executed prefix. Legacy traces show the original call tree without invented decisions.
4. Open an RGB camera link to inspect the recorded array, pixel values and checksum. **Private diagnostics** adds lineage, audit scope, stage latency percentiles and unconfirmed actions when available. A fresh reset and a verified fork have distinct lineage.
5. Verify each trace or export. The overview checks profile and public depth-journal consistency. That indicator alone does not validate provider internals or prove public-only execution. The local diagnostics switch controls display, not access to the underlying files. Use a separate public export for training.

See [Data Engine](DATA_ENGINE.md) for launchers, media controls and the existing collection workflow.
