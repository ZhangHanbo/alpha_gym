# Evaluation Protocol

The eval runner (`alpha_gym/benchmarks/evaluation/runner.py`) walks a (task × policy × split × perturbation × seed) matrix and emits a CSV row + JSON aggregate per cell.

## Task implementation status

Every `TaskSpec` carries a mandatory, registry-enforced
`implementation_status`:

- `implemented` — env + robot construct and run the advertised task; success
  comes from a real predicate over projected state, or the env's own
  criterion declared via `native_success`. **Only these numbers are
  benchmark results.**
- `smoke_placeholder` — a real env runs, but not the advertised task (e.g.
  `dexterous.cabinet_open` is a Franka-ARM stand-in). Pipeline smoke only.
- `spec_only` — declarative roadmap; construction fails or loads an
  unrelated env. Never cite these numbers.

Filter with `--filter "implementation_status=implemented"`.

## Backend matrix

Every implemented task runs on its owned SceneSpec via `--backend`:

| backend | status |
|---|---|
| `maniskill` (default) | all 8 implemented tasks live-verified |
| `pybullet` | all 8 implemented tasks live-verified (hand URDF variants from mani_skill's obj/stl assets) |
| `isaaclab` | translation layer tested; assembly + stepping **verify on Isaac box** (Isaac Sim does not install on this WSL2 machine) |

Cross-backend rows are labeled by the `sim` column; identical geometry,
thresholds, and seeded initial states — different physics engines. A
cross-sim gap measures sim transfer, never noise from a mislabeled cell.

## Success predicates + declarative projection

Every `TaskSpec.success.name` resolves to one entry in
`alpha_gym/benchmarks/success_registry.py`. Predicates are pure functions of
`(obs, info, extras)`. The keys they read (`door_qpos`, `cube_pose`,
`peg_z_in_hole`, …) are supplied by the **declarative projection bindings**
in each task's owned SceneSpec (`alpha_gym/scenes/library/*.yaml`),
evaluated through the middleware's named-entity state API — the SAME code
on every simulator (see `docs/SCENE_SPEC.md`). Tasks without an owned scene
(spec_only roadmap) have no projection and fall back to native flags.

Demo generation and evaluation share ONE success decision:
`success_registry.evaluate_step` (predicate → native flag → legacy
`terminated ∧ reward>0`).

| task (implemented) | predicate | thresholds / notes |
|---|---|---|
| object_centric.franka_tabletop | `cube_lifted_to_target` | lift ≥ 5 cm AND within 5 cm of goal xy (projected `cube_pose`/`target_xy`) |
| object_centric.stack_blocks | `object_in_target_zone` | cubeA within 5 cm of cubeB-top (projected) |
| object_centric.peg_in_hole | `peg_inserted` | peg head ≤ 2 cm from hole center (env axis is x — the key name `peg_z_in_hole` is a distance) AND net peg contact force ≤ 50 N |
| articulated.door_open | `door_open_threshold` | `door_qpos ≥ 0.5` rad (projected; `door_open_frac` also available) |
| articulated.drawer_open | `drawer_qpos_above_threshold` | `drawer_qpos ≥ 0.30` m |
| articulated.faucet_turn | `faucet_turned` | `faucet_qpos ≥ 0.5` rad |
| dexterous.allegro_inhand_cube | `native_success` | env's cumulative-rotation criterion |
| dexterous.trifinger_rotate_cube | `native_success` | env's position+orientation criterion (Level 1); `rot_error_rad` projected for analysis |

Predicates registered for future tasks (`force_closure_satisfied`,
`task_label_matches`, `handover_completed`, `all_subtasks_completed`,
`object_in_target_zone_after_navigation`) evaluate real logic but currently
have no implemented task feeding them.

## Reported metrics (`EvalResult` schema)

```
task_id, sim, robot, episodes, success_rate, wall_clock_s, mean_episode_steps,
horizon, policy,
mean_contact_force, max_contact_force,
subtask_completion_rates, progress_score,
split, seed_lo, seed_hi, perturb_label, dr_axes_applied, dr_axes_skipped,
status, reason
```

`subtask_completion_rates`/`progress_score` populate only when the env or a
projector supplies `info["subtasks_completed"]` (no implemented task does
yet — the fields report `None`, never fabricated values).

## Generalization splits

Splits are code, not JSON sidecars: `alpha_gym/benchmarks/evaluation/splits.py`.

| split | semantics today |
|---|---|
| `train` | episode seeds `[0, 1000)` — demo collection draws from here |
| `test` | episode seeds `[1000, 2000)` — held-out initial states |
| `novel_object` / `novel_instance` / `novel_scene` / `novel_instruction` / `novel_embodiment` | **unimplemented for every current task** — requesting one makes the runner exit non-zero |

The refusal is deliberate: a split name must never silently report
train-distribution numbers as a generalization result. Per-task novel_*
splits are added in code via `register_split(task_id, Split(...))` with
seed ranges + reset options once an env exposes the relevant hooks.

Protocol invariant: the Recorder's default demo seeds lie inside the train
range, so `--split test` always evaluates on initial states no demo saw.

## COLOSSEUM perturbation suite

`alpha_gym/benchmarks/evaluation/perturbations.py` defines 14 axes
(Pumacay et al. 2024) with three levels each (`0=nominal, 1=mid, 2=severe`).
They are applied LIVE through per-backend DR handlers
(`alpha_gym/simulations/domain_randomization/maniskill.py`) and re-applied
after every reset (originals-cached, so multiplicative axes never compound).

| # | axis | ManiSkill support |
|---|---|---|
| 1 | `object_color` | live |
| 2 | `object_texture` | live (procedural textures) |
| 3 | `object_size` | **skipped** — collision geometry is bake-time; render-only scaling would desync physics |
| 4 | `object_mass` | live (CPU sim; skipped after GPU init) |
| 5 | `object_friction` | live (clone-and-swap materials; articulations also scale joint friction) |
| 6 | `lighting_intensity` | live |
| 7 | `lighting_color` | live |
| 8 | `background_texture` | live |
| 9 | `table_height` | live (skipped for cabinet envs — no table) |
| 10 | `table_friction` | live |
| 11 | `distractor_count` | live (CPU sim) |
| 12 | `camera_pose` | live (skipped when the env has no sensors) |
| 13 | `rgb_noise` | live (obs post-processing) |
| 14 | `depth_noise` | live (obs post-processing) |

Per-cell CSV columns `dr_axes_applied` / `dr_axes_skipped` record exactly
what ran. A single-axis cell whose axis was skipped is reported
`status=skipped` — it never masquerades as a perturbed result.

Eval CLI:
- `--perturb none` → only nominal cell
- `--perturb single` → nominal + 14 × {level1, level2} = 29 cells per task
- `--perturb multi` → nominal + 2 stacked levels = 3 cells per task

## CLI usage

```bash
# Smoke matrix with the zero policy (per-task action widths)
python -m alpha_gym.benchmarks.evaluation.runner --tasks all --episodes 5 \
    --filter "implementation_status=implemented" --out-dir eval_out

# Per-task BC eval with COLOSSEUM single-axis sweep
python -m alpha_gym.benchmarks.evaluation.runner --tasks object_centric.peg_in_hole \
    --episodes 20 --policy bc:checkpoints/bc_peg.pt --perturb single \
    --split train --seeds 3 --out-dir eval_out/peg

# Held-out initial states
python -m alpha_gym.benchmarks.evaluation.runner --tasks object_centric.franka_tabletop \
    --episodes 10 --policy bc:checkpoints/bc_tabletop.pt --split test
```

## Statistical reporting & reproducibility

For paper-grade numbers use `--seeds 3` minimum. The JSON report contains:

- `per_cell` — task × split × perturb_label aggregates (mean/std/min/max over seeds);
- `per_task` and `headline` — **nominal cells only** (perturbed conditions
  are never averaged into a task's headline; they aggregate separately in
  `perturbed_headline` and `per_axis`);
- `cells` — per-row seed ranges (`seed_lo..seed_hi`), horizons, DR
  applied/skipped labels;
- `provenance` — git SHA, alpha_gym + mani_skill versions, Python, argv,
  UTC timestamp. Every reported number is reproducible from the report
  alone.
