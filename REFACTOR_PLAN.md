# alpha_gym cleanup plan

Historical plan. See [Environments for agents and policies](docs/ENVIRONMENTS.md#benchmark-package-names) for the current benchmark names and IDs.

Implements [CLEANUP_SPEC.md](CLEANUP_SPEC.md). Working document; delete it with the spec after merge.

**Naming.** `causal_*` is a benchmark-family prefix inherited from the Causal PyBullet benchmarks (dataset `causal_pybullet_dual_franka_composition_v1`).
- In those benchmarks, tasks are generated from independently controlled factors (language program, object layout, target assignment, rendering domain). Each held-out split shifts exactly one factor.
- It does not refer to temporal causality or causal inference, and it is meaningless for T08.
- Phase 2 renames the packages and classes. Persisted identifiers keep the prefix.

## 1. Target

### 1.1 Scope after cleanup

| Area | Contents | Entry points |
| --- | --- | --- |
| **Dual Franka** | `benchmarks/dual_franka/`: single-scene task (pick-and-place, table relay, in-air handover), scripted expert, acceptance suite. `benchmarks/dual_franka_composition/`: composition benchmark and its data pipeline. Franka modules in `simulations/pybullet/` | `make("object_centric.causal_dual_franka_v1")`; `CompositionProgramEnv` (hive-umi); `tools/*dual_franka*`; `alpha-gym-franka-acceptance-video` |
| **Dual Flexiv T08** | `benchmarks/dual_flexiv_rearrangement/`: TAMP via PDDLStream, MPlib motion planning, executor. Flexiv modules in `simulations/pybullet/`, including the UMI action codec. `assets/`, `asset_pipeline/`, `third_party/pddlstream` | `alpha-gym-flexiv-t08`; `alpha-gym-build-flexiv-lod`; `tools/*dual_flexiv*` |
| **Isaac Sim backend** | `packages/alpha-gym-isaac` (PhysX dynamics, RTX rendering), `packages/alpha-gym-remote` (gRPC protocol), `alpha_gym/remote` (PyBullet server, Runtime V2 proxy), `integrations/isaac` (Windows launchers), `examples/remote_sim` | `alpha-gym-isaac`; `alpha-gym-isaac-probe` |
| **Shared core** | `benchmarks/` (task registry, `TaskSpec`, success and placement predicates, `reproducibility.py`), `simulations/` (Runtime V2, controllers, embodiments, domain randomization), `scenes/`, `assets/` | `alpha_gym.benchmarks.{make, make_runtime, list_tasks}` |

### 1.2 Dependencies

```
hive-umi ─────▶ dual_franka_composition ──▶ dual_franka ──▶ shared core
dual_flexiv_rearrangement ──▶ third_party/pddlstream, shared core     (loaded only when T08 is used)
alpha-gym-isaac ──▶ alpha-gym-remote ◀── alpha_gym/remote ──▶ shared core
alpha-gym-isaac ──▶ dual_franka_composition.render   (dataset replay in Isaac Sim)
```

### 1.3 Final layout

```
alpha_gym/                                     ~358 tracked files
├── README.md · pyproject.toml · uv.lock · .gitignore · .gitmodules · .codex/ · .lark-project-files.json
├── artifacts -> /home/zhb/datasets/alpha_gym/artifacts      untracked symlink
├── .github/              workflows/ci.yml · scripts/{wheel,remote_wheel,run_remote_wheel,isaac_wheel}_smoke.py
├── alpha_gym/                                 86 modules, ~22.9k lines
│   ├── benchmarks/
│   │   ├── __init__ · _spec · success_registry · placement · reproducibility
│   │   ├── dual_franka/                       env, scene, programs, scripted expert (expert, motion,
│   │   │                                      handover, release), acceptance, evaluation, video
│   │   ├── dual_franka_composition/           benchmark: runtime, legacy_schema, scene, plans, rollout
│   │   │                                      data: dataset, format, samples, render, validate, integrity,
│   │   │                                      replay, holdout, loader, normalization, npz
│   │   └── dual_flexiv_rearrangement/         spec, scene, layout, world, assets, tamp, pddl_worker,
│   │                                          motion_planning, executor, runner, dependencies; pddl/, assets/
│   ├── simulations/
│   │   ├── base · controllers · reset · runtime_registry · runtime_v2
│   │   ├── domain_randomization/ · embodiments/ (franka, dual_franka, dual_flexiv)
│   │   └── pybullet/   Franka: world, franka, supervisor, collision, grasp, action, config
│   │                   Flexiv: flexiv_world, flexiv, flexiv_config, flexiv_umi_action
│   ├── scenes/               spec, projection, library/causal_dual_franka_v1.yaml
│   ├── remote/               mapping, pybullet_server, runtime
│   ├── assets/               registry, provenance, textures/, r1_dual_flexiv_umi3_lod_v1/ (37 MB)
│   ├── asset_pipeline/       flexiv_lod
│   └── __init__ · video_artifacts · py.typed
├── packages/
│   ├── alpha-gym-remote/     gRPC protocol: proto and stubs, client, server, codec
│   └── alpha-gym-isaac/      Isaac Sim backend: adapter, controllers, serve, probe, replay, render
├── integrations/isaac/       Windows install/launch scripts, CLI shims
├── tools/                    13 CLIs: Dual Franka acceptance; composition generate/validate/replay/audit;
│                             T08 run/render; LOD build/benchmark
├── examples/                 dual_franka_closed_loop, dual_franka_acceptance_video, dual_flexiv_umi_pybullet,
│                             remote_sim/
├── tests/                    62 test files: unit/, integration/, e2e/, regression/ (golden/), remote/,
│                             third_party/; fixtures/
├── docs/                     10 maintained docs (listed in the spec)
└── third_party/pddlstream    submodule with local patch
```

### 1.4 Size

| | Baseline commit | After cleanup |
| --- | --- | --- |
| Tracked files | 851 | ~358 |
| `alpha_gym/` modules (lines) | 105 (26.1k) | 86 (~22.9k) |
| Test files | 82 | 62 |
| Tool CLIs | 15 | 13 |
| Docs in `docs/` | 51 | 10 |
| `surveys/`, `search_cache/`, `.legacy/` | 410 | 0 |

The figures exclude any tests that Phase 3 adds.

## 2. Phases

| Phase | Commits | Behavior | Exit criterion |
| --- | --- | --- | --- |
| 0. Baseline | (your commit) | — | Baseline outputs recorded twice |
| 1. Remove | C1–C4 | Unchanged | §7.2, against baseline |
| 2. Restructure | C5–C8 | Unchanged | §7.2, against baseline; Flexiv import check |
| 3. Fix | C9, then one commit per root cause | Changes where a fix requires | §6 acceptance; new baseline outputs |
| 4. Relocate artifacts | C-last | Unchanged | Default paths resolve through the symlink |

Tag `cleanup-p2` after Phase 2. Phases 1–2 can merge on their own if Phase 3 takes longer.

## 3. Phase 0 — Baseline

1. **You:** commit the uncommitted changes on `fix/freeze-audit-20261007` (27 modified, 35 untracked files).
   - The commit must include:
     - `causal_dual_franka_composition/{runtime,holdout,integrity,replay}.py` and `benchmarks/reproducibility.py`;
     - `tools/{freeze_dual_franka_producer,replay_dual_franka_composition}.py`;
     - the new tests and fixtures;
     - `docs/VERSION_REVIEW_20261009.md`.
   - Why it matters: `CompositionProgramEnv`, which hive-umi calls, exists only in the uncommitted `runtime.py`.
   - Exclude `CLEANUP_SPEC.md` and `REFACTOR_PLAN.md`. Committing the `.codex/` and `.lark-project-files.json` edits is your choice. The pddlstream submodule's local patch stays as is.
2. Tag the commit `pre-cleanup`; create `cleanup/lean` from it.
3. `uv sync --frozen --extra dev --extra data --extra video --extra flexiv-rearrangement --extra learning --extra remote`
4. Record baseline outputs into `before/` and `before2/` (§7.1).

## 4. Phase 1 — Remove

### 4.1 Removals (490 files)

| ID | Removed | Files |
| --- | --- | --- |
| R1 | Evaluation harness: `alpha_gym/benchmarks/evaluation/{__init__,perturbations,runner,splits}.py`, `alpha_gym/scenes/support.py` | 5 |
| R2 | Behavior cloning, data collection, teleoperation: `alpha_gym/baselines/` (12), `tools/data_gen/` (3), `alpha_gym/simulations/obs_utils.py` | 16 |
| R3 | Tests of R1–R2 (see the list below) | 18 |
| R4 | `docs/` except the 10 kept: audits, Isaac/remote records, Flexiv and Franka plans and reports, LaTeX/PDF, CSV matrices, `TAXONOMY.md`. Also delete the 24 git-ignored LaTeX byproducts locally | 41 |
| R5 | `surveys/`, `search_cache/` | 404 |
| R6 | `.legacy/` | 6 |

R3 removes these tests:
- `e2e/test_train_bc_{smoke,v2}`
- `integration/test_{data_gen_pipeline,dual_arm_collection,eval_runner_cli,teleop_recording}`
- `unit/test_{dataset_schema_v07,episode_validator,eval_result_schema,generator_cleanup,lerobot_writer,perturb_label_parse,perturbations,rollout_success,scene_support,splits,task_filter,teleop_drivers}`

### 4.2 Edits required by the removals

| ID | File | Change |
| --- | --- | --- |
| E1 | `pyproject.toml` | Delete the `alpha-gym-eval` entry point; drop `.legacy`, `surveys`, `search_cache` from ruff `extend-exclude` |
| E2 | `.github/workflows/ci.yml` | Delete the `alpha-gym-eval --help` smoke line |
| E3 | `.github/scripts/wheel_smoke.py` | Replace `backend_qpos` (from the removed `obs_utils`) with its runtime branch inline: concatenate `env.runtime.robot_state(n).qpos` over `env.runtime.robot_names`; assert shape `(14,)` |
| E4 | `README.md` | Delete the `alpha-gym-eval` line and the `TAXONOMY.md` link; in the architecture sketch, `evaluation / rollout / dataset / BC` → `rollout / dataset` |
| E5 | `docs/EVAL_PROTOCOL.md` | List the remaining entry points (scripted expert, composition rollouts, `alpha-gym-flexiv-t08`, hive-umi's evaluation runner); delete the `alpha-gym-eval`, seed-partition (`splits.py`) and perturbation text |
| E6 | `docs/DATA_FORMAT.md` | Delete the generic LeRobot-writer sections (layout, schema, metadata, adapters, versioning, authoring); keep physical-control provenance; state that `format.py` defines the composition format |
| E7 | `docs/{SETUP,SCENE_SPEC}.md` | Delete the `alpha-gym-eval` example and the `scenes.support` sentence |
| E8 | `docs/{SETUP,CONTROL_AND_EVALUATION_CONTRACT,SIMULATION_SUPPORT}.md` | Repoint links to removed docs to the `pre-cleanup` tag |

### 4.3 Commits

| Commit | Contents | Check |
| --- | --- | --- |
| C1 Remove evaluation harness | R1; 9 tests (7 harness tests, plus 2 BC tests that import the harness); E1 (entry point); E2 | Unit tests; import check |
| C2 Remove BC, data collection, teleoperation | R2; the remaining 9 tests; E3 | Full test suite; wheel smoke |
| C3 Prune docs | R4; E4–E8 | Reference sweep; kept-doc links |
| C4 Remove research material and archive | R5; R6; E1 (ruff excludes) | ruff on CI paths |

## 5. Phase 2 — Restructure (no behavior change)

| Commit | Change |
| --- | --- |
| C5 Delete dead code | `success_registry.evaluate_step` and its `__all__` entry; `causal_dual_franka/compatibility.py` and `tests/unit/test_dual_franka_compatibility.py` |
| C6 Remove the task taxonomy | `_spec.py`: delete the 7 `Literal` types, 7 value tuples and 7 `TaskSpec` fields (`tier`, `contact_richness`, `prehensile`, `language_conditioned`, `mobile_base`, `bimanual`, `generalization_axes`). `benchmarks/__init__.py`: delete their registration checks. Both task `spec.py` files: delete the field values. Delete `tests/unit/test_taxonomy_flags.py`. Other `TaskSpec` fields are unchanged |
| C7 Load Flexiv code lazily | `simulations/embodiments`: resolve `dual_flexiv` on first lookup. `simulations/pybullet/__init__.py` and the T08 package `__init__`: export the Flexiv world names via module `__getattr__` (PEP 562). T08 `spec.py`: import `TabletopRearrangementWorld` inside `_build_runtime` |
| C8 Rename | `git mv` per the spec's rename table. Update module paths and class names in code, tests, tools, examples, `packages/alpha-gym-isaac`, `pyproject.toml` (2 entry points, 6 package-data globs), docs and README. In the same change, update the 4 imports in hive-umi's `hive/eval/envs/dual_franka.py`. Persisted identifiers stay; no aliases |

Each commit runs the full test suite. After C8, run all of §7.

## 6. Phase 3 — Fix (behavior changes)

**C9: close R01/R02.** Reproduce both as described in `docs/VERSION_REVIEW_20261009.md` (in git history at `pre-cleanup`):

| Issue | Reproduction must show |
| --- | --- |
| R01 | On a normal task, predictive clearance stays 6 mm after `set_task`. 0.25 mm applies only between handover entry and exit. An injected +1 mm gap is still reported |
| R02 | Freezing an unrelated source tree, then calling `run_frozen_protocol`, is rejected before the first physics step |

- The baseline commit appears to implement both: the separate `handover_contact_object` state, the `loaded_source_root` check, and the tests `test_handover_clearance_state.py` and `test_frozen_protocol.py::test_freeze_and_run_reject_unrelated_tree_before_physics`.
- If the reproductions pass, record the closure in `docs/CONTROL_AND_EVALUATION_CONTRACT.md`.
- Otherwise, fix `env.py`/`collision.py` (R01) or `evaluation.py` (R02).

**C10…: fix the 6 failing physics-acceptance tests, one commit per root cause.** The test IDs come from the baseline `junit.xml`; the symptoms below are from the review.

| Case | Failure |
| --- | --- |
| In-air handover, left → right | `SAFETY_VIOLATION` at step 221 |
| In-air handover, right → left | `SAFETY_VIOLATION` at step 236 |
| Central source region, largest object (rank 2) | `TRACKING_TIMEOUT` at step 1,131 |
| Composition `test_id_02` | Segment 1, `SAFETY_REJECT`: predicted fingertip–block distance −2.04 mm |
| Composition `train_pair_04` | Segment 2, `TRACKING_TIMEOUT`: orientation error 1.1454 rad |
| Composition `test_semantic_00` | Segment 0, `TRACKING_TIMEOUT`: position error 87.5 mm, orientation error 0.1622 rad |

**Rules:**
- Fix the scripted expert or motion primitives (`expert.py`, `motion.py`, `handover.py`, `release.py`) or the scene sampler. Never relax safety margins, success predicates, tracking tolerances or assertions.
- If a case is physically infeasible rather than an expert defect, stop and decide with you before changing the task set.
- After each fix, run the full test suite and `tools.validate_dual_franka --profile full`.

**Acceptance:**
- The R01/R02 reproductions and the 6 tests pass; no other test changes outcome.
- Record new baseline outputs (`p3/`) and document their differences from `p2/` in `CONTROL_AND_EVALUATION_CONTRACT.md`. Expected differences: expert rollouts and generated trajectories.
- Data generated after Phase 3 differs from earlier data. Earlier datasets stay tied to their frozen producers.

**Not included:** the Isaac position-control acceptance (RMS 0.0210 > 0.020 rad).

## 7. Verification

### 7.1 Baseline outputs

Run at `pre-cleanup` into `before/` and `before2/`, and after each phase into `p1/`, `p2/` and `p3/`. The output directory is `/home/zhb/datasets/alpha_gym_cleanup/`, outside the repo.

```bash
OUT=/home/zhb/datasets/alpha_gym_cleanup/before    # before2 | p1 | p2 | p3
mkdir -p "$OUT"
uv run --frozen pytest -q -m "not gpu" -rA --junitxml "$OUT/junit.xml"
uv run --frozen python -m tools.preflight_dual_franka --json > "$OUT/preflight.json"
uv run --frozen python -m tools.validate_dual_franka --profile quick --output "$OUT/validate_quick.json"
uv run --frozen python -m tools.generate_dual_franka_composition --output "$OUT/compo" \
  --max-episodes 1 --train-replicas 1 --eval-replicas 1 --workers 1
uv run --frozen python -m tools.validate_dual_franka_composition "$OUT/compo" --allow-partial > "$OUT/compo_validate.txt"
uv run --frozen python -m tools.replay_dual_franka_composition --root "$OUT/compo" --output "$OUT/replay.json"
uv run --frozen python /home/zhb/datasets/alpha_gym_cleanup/hive_adapter_check.py > "$OUT/hive_adapter.json"
uv run --frozen alpha-gym-flexiv-t08 --output-dir "$OUT/t08"
```

### 7.2 Pass criteria (phases 1 and 2, against `before`)

| Spec criterion | Check |
| --- | --- |
| Tests | Per-test outcome (pass/fail/skip) identical in `junit.xml`. Expected differences: removed tests, and renamed test IDs mapped old → new |
| Behavior | Bitwise-identical `hive_adapter.json`; composition arrays (hash of every `.npz` array and parquet column); validation and replay results; preflight; quick validation; T08 summary |
| Excluded from the comparison | Implementation-identity fields, which change with any code edit (`implementation_contract`, `source_*sha256`, `loaded_implementation`, `validator_implementation`); fields that differ between `before` and `before2` (timestamps, durations, absolute paths); videos |
| CI | §7.4 gives baseline results |
| Imports | §7.3 checks pass |

Isaac Sim itself (Windows, PhysX) is not run locally. Its code changes only by the rename; contract tests and the wheel smoke cover the interface.

### 7.3 Helper checks

`hive_adapter_check.py` makes exactly the calls of hive-umi's adapter (`hive/eval/envs/dual_franka.py`). It resolves the composition package under its old or new name:

```python
import hashlib, importlib, json
from dataclasses import replace
import numpy as np
from alpha_gym.simulations.runtime_v2 import ActionCommand

for base in ("alpha_gym.benchmarks.dual_franka_composition", "alpha_gym.benchmarks.causal_dual_franka_composition"):
    try:
        runtime = importlib.import_module(base + ".runtime")
        break
    except ModuleNotFoundError:
        continue
schema, rollout, scenes = (importlib.import_module(f"{base}.{m}") for m in ("legacy_schema", "rollout", "scene"))

sha = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
rows = []
for seed in (0, 1):
    for domain in ("id", "visual_ood"):
        for program in schema.atomic_programs()[:2]:
            env = runtime.CompositionProgramEnv(scene=scenes.make_composition_scene(seed, domain=domain),
                                                program=program, sampled_initial_configuration=True,
                                                config=replace(rollout.composition_sim_config(), max_control_steps=30))
            env.reset(seed=seed)
            # 18-D command per arm: 7 joint positions, gripper width (m), gripper force (N)
            hold = np.concatenate([np.r_[env.robot_state(n).qpos, 0.08, 20.0] for n in env.robot_names])
            for t in range(30):
                command = hold + 0.02 * np.sin(0.3 * t) * (np.arange(18) % 9 < 7)  # perturb joints only
                result = env.step(ActionCommand(command, "dual_franka_joint_position_width_force_v1", "joint"))
                obs = env.policy_observation(render=True)
                rows.append({"seed": seed, "domain": domain, "program": program.text_en, "t": t,
                             "images": {k: sha(v) for k, v in sorted(obs["images"].items())},
                             "proprio": sha(np.asarray(obs["proprio"], np.float32)),
                             "motor_command": sha(np.asarray(result.info["supervisor"]["motor_command"], np.float64)),
                             "score": result.info.get("program"),
                             "done": [result.terminated, result.truncated]})
                if result.terminated or result.truncated:
                    break
            env.close()
print(json.dumps(rows, default=str))
```

**Import check.**
- Phase 1 asserts `removed` only and uses the old package name.
- The Flexiv assertion applies from C7 on.
- The lightweight UMI action codec (`flexiv_umi_action`) is allowed, because T08 registration needs its action contract.

```bash
uv run --frozen python -c "
import sys
import alpha_gym.benchmarks.dual_franka_composition.runtime, alpha_gym.benchmarks.dual_franka_composition.dataset
from alpha_gym.benchmarks import list_tasks
assert len(list_tasks()) == 2
loaded = set(sys.modules)
removed = sorted(m for m in loaded if m.startswith(('alpha_gym.baselines', 'alpha_gym.benchmarks.evaluation'))
                 or m in ('alpha_gym.scenes.support', 'alpha_gym.simulations.obs_utils'))
flexiv_sim = {'alpha_gym.simulations.pybullet.' + m for m in ('flexiv', 'flexiv_world', 'flexiv_config')}
flexiv_sim |= {'alpha_gym.simulations.embodiments.dual_flexiv'}
flexiv_sim |= {'alpha_gym.benchmarks.dual_flexiv_rearrangement.' + m
               for m in ('world', 'executor', 'tamp', 'motion_planning', 'runner', 'pddl_worker')}
assert not removed and not (loaded & flexiv_sim), (removed, sorted(loaded & flexiv_sim))"
```

**Reference sweep.** It must print nothing; persisted identifiers such as `object_centric.causal_dual_franka_v1` don't match.

```bash
# removal sweep: from C3 on
git grep -nE "alpha_gym\.baselines|benchmarks\.evaluation|obs_utils|scenes\.support|tools\.data_gen|alpha-gym-eval|surveys/|search_cache|\.legacy|TAXONOMY\.md|\]\([^)]*_20[0-9]{6}\.(md|pdf|tex|csv)" \
   -- . ':!uv.lock' ':!.lark-project-files.json'
# rename sweep: from C8 on
git grep -nE "benchmarks[./]causal_|CausalDualFrankaEnv|CausalSceneSpec|examples[./]causal_|test_causal_" \
   -- . ':!uv.lock' ':!.lark-project-files.json'
```

### 7.4 CI parity

Run at the baseline and after each phase.

```bash
uv run --frozen ruff check alpha_gym tests packages integrations tools examples .github/scripts
uv run --frozen ruff format --check alpha_gym tests packages integrations tools examples .github/scripts
uv run --frozen mypy alpha_gym
uv run --frozen mypy alpha_gym/remote packages/alpha-gym-remote/src/alpha_gym_remote --exclude remote_sim_pb2
uv run --frozen pytest -q tests/remote
uv lock --check
uv build && uv build packages/alpha-gym-remote --wheel --out-dir dist/remote \
  && uv build packages/alpha-gym-isaac --wheel --out-dir dist/isaac
# then the three wheel smoke tests as in .github/workflows/ci.yml
```

## 8. Phase 4 — Relocate artifacts

1. `mkdir -p /home/zhb/datasets/alpha_gym && mv artifacts /home/zhb/datasets/alpha_gym/artifacts`. Both are on the same filesystem, so the move is a rename.
2. `ln -s /home/zhb/datasets/alpha_gym/artifacts artifacts`. Tool defaults and Isaac scripts keep writing and reading `artifacts/...`.
3. **C-last:** in `.gitignore`, change `artifacts/` → `/artifacts`; a directory-only pattern does not match the symlink.
4. **Check:**
   - `git status` is clean;
   - `artifacts/remediation_20261019` resolves;
   - `alpha-gym-flexiv-t08` writes through the link by default.

## 9. Risks and rollback

| Risk | Mitigation |
| --- | --- |
| A removed or renamed module is still referenced by a string or entry point | Import checks; full test suite; baseline outputs through the real entry points; reference sweep; Isaac wheel smoke |
| Lazy imports change registration side effects | `list_tasks()` check; registry tests; identical T08 output |
| `pytest.importorskip` turns a breakage into a skip | Compare per-test outcomes, including skips |
| T08 or generation is not deterministic run to run | `before` vs `before2` identifies such fields. If core results differ, compare only success, plan and step counts, and record that |
| A Phase 3 fix is open-ended (expert debugging) | One commit per root cause, each reviewed on its own. Phases 1–2 can merge from `cleanup-p2` first |
| Phase 3 changes generated data | Documented in `CONTROL_AND_EVALUATION_CONTRACT.md`; earlier datasets keep their frozen producers |
| Isaac scripts on Windows read through `\\wsl$` and may not follow the symlink | Check once; otherwise pass explicit `-Inputs`/`-Output` paths |
| `.lark-project-files.json` lists deleted and renamed paths | Tool config, out of scope; refresh with your Lark tooling after merge |

**Rollback:**
- Revert individual commits on `cleanup/lean`, or reset to `cleanup-p2` or `pre-cleanup`.
- Phase 4 is undone with `rm artifacts && mv /home/zhb/datasets/alpha_gym/artifacts .`.

**Merge:** after review, `cleanup/lean` → `fix/freeze-audit-20261007` → `master` (which is 7 commits behind).
