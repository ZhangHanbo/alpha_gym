# Evaluation Protocol

The eval runner (`alpha_gym/benchmarks/evaluation/runner.py`) walks a (task × policy × split × perturbation × seed) matrix and emits a CSV row + JSON aggregate per cell.

## Per-direction success predicates

Every `TaskSpec.success.name` resolves to one entry in `alpha_gym/benchmarks/success_registry.py`. Predicates are pure functions of `(obs, info, extras)`.

| direction | predicate(s) | thresholds |
|---|---|---|
| dexterous (in-hand) | `cube_rotated_to_target_within_tol` | `angle_tol_rad=0.087`, `drop_threshold_m=0.05` |
| dexterous (synthesis) | `force_closure_satisfied` | rank ≥ 4 |
| dexterous (functional) | `task_label_matches` | downstream tool-use fired |
| object_centric (pick/place) | `object_in_target_zone`, `cube_lifted_to_target` | `distance_threshold_m=0.05` |
| object_centric (peg) | `peg_inserted` | `z_threshold_m=0.02`, `max_force_N=50.0` |
| articulated (door) | `door_open_threshold` | `door_qpos_threshold=0.5` |
| articulated (drawer) | `drawer_qpos_above_threshold` | `drawer_qpos_threshold=0.30` |
| articulated (faucet) | `faucet_turned` | `faucet_qpos_threshold=0.5` |
| mobile (pick/place) | `object_in_target_zone_after_navigation` | object zone ≤ 5cm AND base ≤ 20cm |
| long_horizon | `all_subtasks_completed` | every subtask predicate fired |

## Reported metrics (`EvalResult` schema)

```
task_id, sim, robot, episodes, success_rate, wall_clock_s, mean_episode_steps,
mean_contact_force, max_contact_force,
subtask_completion_rates, progress_score,
split, perturb_label, status, reason,
instruction_paraphrase_sr
```

Headline metric per direction:

| direction | headline | robustness | generalization |
|---|---|---|---|
| dexterous (in-hand) | success_rate | mean_contact_force | novel_object SR |
| dexterous (synthesis) | force_closure SR + sim2real SR | grasp diversity | hand morphology transfer |
| object_centric | success_rate | COLOSSEUM aggregate | novel_object + novel_scene |
| articulated | success_rate | joint range achieved | category transfer |
| mobile | success_rate | navigation distance/time | novel_scene (kitchen layout) |
| long_horizon | progress_score + full SR | per-subtask SR | novel_instruction (paraphrase) |

## Generalization splits

Per-task splits live at `alpha_gym/benchmarks/evaluation/splits/<task_id>.json` (created on demand). Schema:

```json
{
  "train": {"object_ids": [...], "scene_ids": [...], "instructions": [...]},
  "test": {
    "novel_object":      {"object_ids": [...]},
    "novel_instance":    {"object_ids": [...], "shape_jitter": 0.1},
    "novel_scene":       {"scene_ids": [...]},
    "novel_instruction": {"instructions": [...paraphrased...]},
    "novel_embodiment":  {"embodiment_names": ["leap_v2"]}
  }
}
```

Eval CLI: `--split train | novel_object | novel_instance | novel_scene | novel_instruction | novel_embodiment`.

## COLOSSEUM perturbation suite

`alpha_gym/benchmarks/evaluation/perturbations.py` defines 14 axes (Pumacay et al. 2024). Each axis maps to one DR key on `SimBackend.apply_dr`. Three levels per axis: `0=nominal`, `1=mid`, `2=severe`.

| # | axis | DR key |
|---|---|---|
| 1 | object color | `object_color` |
| 2 | object texture | `object_texture` |
| 3 | object size | `object_size` |
| 4 | object mass | `object_mass` |
| 5 | object friction | `object_friction` |
| 6 | lighting intensity | `lighting_intensity` |
| 7 | lighting color | `lighting_color` |
| 8 | background texture | `background_texture` |
| 9 | table height | `table_height` |
| 10 | table friction | `table_friction` |
| 11 | distractor count | `distractor_count` |
| 12 | camera pose | `camera_pose` |
| 13 | RGB noise | `rgb_noise` |
| 14 | depth noise | `depth_noise` |

Eval CLI:
- `--perturb none` → only nominal cell
- `--perturb single` → nominal + 14 × {level1, level2} = 29 cells per task
- `--perturb multi` → nominal + 2 stacked levels = 3 cells per task

## CLI usage

```bash
# Smoke matrix with zero policy
python -m alpha_gym.benchmarks.evaluation.runner --tasks all --episodes 5 --perturb none \
    --out /tmp/results.csv --out-report /tmp/report.json

# Per-task BC eval with COLOSSEUM single-axis sweep
python -m alpha_gym.benchmarks.evaluation.runner --tasks object_centric.peg_in_hole \
    --episodes 20 --policy bc:/tmp/bc.pt --perturb single \
    --split train --seeds 3 --out-report /tmp/peg_eval.json

# Generalization: novel-object split, no perturbation
python -m alpha_gym.benchmarks.evaluation.runner --tasks long_horizon.libero_100_00 \
    --episodes 10 --policy bc:/tmp/libero_bc.pt --split novel_object
```

## Statistical reporting

For paper-grade numbers: `--seeds 3` minimum (the runner reports mean / std / min / max in `per_task` aggregates of the JSON report). Aggregates are produced in `_build_report` and indexed by perturbation axis (`per_axis`) for easy COLOSSEUM tables.
