# alpha_gym cleanup — specification

Historical specification. See [Environments for agents and policies](docs/ENVIRONMENTS.md#benchmark-package-names) for the current benchmark names and IDs.

Approved 2026-11-11; extended the same day with restructuring, physics fixes and the `artifacts/` relocation. Implementation: [REFACTOR_PLAN.md](REFACTOR_PLAN.md).

## Goal

| Phase | Goal | Behavior |
| --- | --- | --- |
| 1. Remove | Delete code, docs and repository material that no maintained feature uses | Unchanged |
| 2. Restructure | Descriptive package names; Dual Franka loads without Flexiv code; no dead code; no unused task taxonomy | Unchanged |
| 3. Fix | Close R01/R02; make the 6 failing physics-acceptance tests pass | Changes where a fix requires |
| 4. Relocate | Move `artifacts/` (11 GB) out of the repository directory | Unchanged |

## Keep

| Area | Contents |
| --- | --- |
| **Dual Franka** | Single-scene task with scripted expert and acceptance suite. Composition benchmark (multi-step language programs), including the API hive-umi calls: `CompositionProgramEnv`, `ProgramSpec`, `CompositionSceneSpec`, `make_composition_scene`, `composition_sim_config`, `ActionCommand`. Training-data pipeline: generate, render, validate, replay |
| **Dual Flexiv T08** | R1 frame with two Rizon 4 arms and UMI3 grippers. Tabletop rearrangement via TAMP (`third_party/pddlstream`, local patch included). UMI action codec, LOD assets and asset pipeline |
| **Isaac Sim backend** | `packages/alpha-gym-isaac`, `integrations/isaac`, and the gRPC remote-simulation protocol it depends on: `packages/alpha-gym-remote`, `alpha_gym/remote`, `examples/remote_sim` |
| **Shared core** | Task registry and `TaskSpec`, `SceneSpec`, Runtime V2, controllers, embodiments, domain randomization, assets, `reproducibility.py`, `video_artifacts.py` |

Also kept: the tests, tools, examples and CI covering these areas, `README.md`, and 10 docs:
- `docs/{SETUP, DATA_FORMAT, CONTROL_AND_EVALUATION_CONTRACT, EVAL_PROTOCOL, SCENE_SPEC, SIMULATION_SUPPORT, REPO_INTEGRATION, DUAL_FLEXIV_PYBULLET_ADAPTER, PYBULLET_TABLETOP_REARRANGEMENT_VISUAL_NOTES, HUGGINGFACE_DATASET_CARD_DUAL_FRANKA}.md`

## Remove

| # | What |
| --- | --- |
| 1 | Generic evaluation harness (`alpha-gym-eval`): `benchmarks/evaluation/`, `scenes/support.py` |
| 2 | Behavior cloning, data collection and teleoperation: `alpha_gym/baselines/`, `tools/data_gen/`, `simulations/obs_utils.py` |
| 3 | The tests that cover only removed code |
| 4 | 40 dated docs (audits, plans, reports, LaTeX/PDF, retention CSVs), and `TAXONOMY.md` |
| 5 | Literature surveys and web-search cache: `surveys/`, `search_cache/` |
| 6 | `.legacy/` |
| 7 | Dead code: `success_registry.evaluate_step`, `causal_dual_franka/compatibility.py` |
| 8 | The task taxonomy, used only by the removed harness: `TaskSpec` fields `tier`, `contact_richness`, `prehensile`, `language_conditioned`, `mobile_base`, `bimanual`, `generalization_axes` |

## Rename

| Old | New |
| --- | --- |
| `benchmarks/causal_dual_franka/` | `benchmarks/dual_franka/` |
| `benchmarks/causal_dual_franka_composition/` | `benchmarks/dual_franka_composition/` |
| `benchmarks/causal_dual_flexiv_tabletop_rearrangement/` | `benchmarks/dual_flexiv_rearrangement/` |
| `CausalDualFrankaEnv`, `CausalSceneSpec` | `DualFrankaEnv`, `DualFrankaSceneSpec` |
| `examples/causal_dual_franka_*.py`, `tests/**/test_causal_dual_franka_*.py` | `…dual_franka_*` |

**Stay unchanged:** identifiers that are persisted or used as registry keys. These are the task IDs, runtime IDs, the scene-library ID `causal_dual_franka_v1`, dataset and format IDs, and the renderer name.

**No compatibility aliases:** hive-umi's adapter is updated in the same change.

## Constraints

- **Phases 1, 2 and 4 change no behavior.** A Phase 3 fix never relaxes safety margins, success predicates, tracking tolerances or test assertions.
- **Unchanged throughout:**
  - dependencies, `uv.lock` and dataset formats;
  - untracked data other than `artifacts/` (`output/`, `build/`, `dist/`);
  - tool configs (`.codex/`, `.lark-project-files.json`) and git history.
- **Existing datasets need their frozen producer.** Every change alters the source hash that generated datasets record, so existing datasets are rendered and replayed with their frozen producer. This is already the case for released data.

## Done when

1. **Phases 1–2:**
   - Kept tests have the same outcomes as at the baseline commit.
   - Identical outputs from: the hive-umi adapter on fixed cases, a fixed-seed 1-episode composition generation (with validation and replay), the default T08 run, the preflight and the quick validation. Implementation-identity and non-deterministic fields are excluded.
   - Both CI jobs give baseline results.
   - Importing Dual Franka loads neither removed modules nor Flexiv simulation code.
2. **Phase 3:**
   - The R01/R02 reproductions and the 6 tests pass.
   - No other test changes outcome.
   - Behavior differences are documented, and new baseline outputs are recorded.
3. **Phase 4:** `artifacts/` lives at `/home/zhb/datasets/alpha_gym/artifacts`, linked from the repository, and default output paths still work.
