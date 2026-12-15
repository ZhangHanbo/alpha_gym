# Benchmark cards and support matrix

An interactive launch inspects a case. It never submits a score. Use the complete-split evaluator for comparisons and disclose all interactive exposure to evaluation data. External protocols are Alpha Gym reporting cohorts using native task logic. A result does not constitute an upstream leaderboard submission.

| Protocol | Tasks | Reporting population | Development or exploration | Native controls |
| --- | ---: | --- | --- | --- |
| [Franka Dual PnP Compose v1](FRANKA_BENCHMARK.md) | 24 | 50 replicas each, 1,200 total | 24 historical-order programs × 5 independent replicas | 18 joint, width and force targets |
| [LIBERO Classic v1](LIBERO.md) | 130 | 6,500 saved states | Inspect any saved state | 7 Cartesian and gripper inputs |
| [LIBERO-Pro v1](LIBERO.md) | 160 | 8,000 saved states | Seeded reset in Playground | 7 Cartesian and gripper inputs |
| [RoboCasa365 v1](ROBOCASA.md) | 317 | 15,850 deterministic requests per kitchen split | 48 additional exploration tasks and custom kitchens | 12 PandaOmron values |
| [BEHAVIOR-1K 2026](#behavior-1k-2026) | 100 | 1,000 public reporting cases | 1,000 additional public cases plus 30,000 train cases | 23 stock R1Pro values |

## Franka Dual PnP Compose

The experiment measures ordered composition of known clauses. Both color and initial-region families use six destination permutations and two new execution orders. Final target configurations can overlap historical tasks. Every episode requires nine stable placements, all ordering constraints and native safety. The budget is 20,000 actions at 20 Hz. Simulation runs at 240 Hz. Inputs are the English instruction, 16 proprioceptive values and three RGB images. Report full-sequence success and program-level bootstrap intervals. The public reset audit covers all 1,320 cases. Solvability and policy performance are separate empirical questions.

The 258 legacy programs and 12,900 historical replicas cover training, validation, in-distribution, composition, paraphrase, semantic and visual splits. These are development resources. They were previously used for debugging. The v1 evaluation set is public and has no blindness guarantee.

## LIBERO Classic and LIBERO-Pro

Select the suite, perturbation where applicable, task and initial state 0–49. Classic includes native suites Spatial, Object, Goal, Long (10) and 90. Pro covers Position, Object, Language and Task across the first four suites. The Environment perturbation without a complete initial-state population and the separate seven-category expansion are outside this version. The native BDDL and state-file digests identify each task. After settling, the per-suite budgets are 220, 280, 300, 520 and 400 actions respectively. Both use the native goal predicate. Report suite success and, for Pro, the perturbation breakdown. See [runtime pins and initialization](LIBERO.md).

## RoboCasa365

The catalog contains 65 atomic and 300 composite tasks. Task sets overlap. Target50 and Pretrain300 select tasks, while target and pretrain choose the kitchen and object pool. The [scenario generator](../alpha_gym/benchmarks/robocasa365/__init__.py) maps task, kitchen split and index to a deterministic seed. Track the actual layout, style and initial state hash. Use the native success predicate and dataset horizon. The 48 tasks without an upstream budget are marked **Exploration only** and capped at 1,000 control ticks. A custom layout, style or seed is exploratory. See [kitchen constraints and installed assets](ROBOCASA.md).

## BEHAVIOR-1K 2026

The activity fixes one of seven scene models and its rooms. Filters restrict the activity selection. They never substitute a different scene. Train indices are 0–299 for 50 activities and 1–300 for the other 50. Public cases 0–19 map to the native public file range 301–320. The dashboard defaults to 10 for development. The versioned reporting interface restricts selection to 0–9. Hidden tests are unavailable. The challenge runtime uses its native human-duration timeout and final success condition. It preserves native metrics. Interactive observations include three onboard RGB-D cameras. The cross-benchmark reporting interface passes RGB, proprioception and instruction.

The [activity metadata](https://github.com/StanfordVL/BEHAVIOR-1K/blob/a8247a8cc1633fe1ca0cc66aa07243d46c64f155/docs/challenge/task_data.json) and [public instance archive](https://huggingface.co/datasets/behavior-1k/zipped-datasets) supply the offline index. A task without a published instruction uses the upstream activity name in search. The loaded worker remains authoritative for the episode. See [challenge evaluation](https://github.com/StanfordVL/BEHAVIOR-1K/blob/a8247a8cc1633fe1ca0cc66aa07243d46c64f155/docs/challenge/evaluation.md).

```sh
python -m tools.index_remote_cases --challenge /data/2026-challenge-task-instances \
  --tasks /src/BEHAVIOR-1K/docs/challenge/task_data.json > /tmp/activities.json
diff -u alpha_gym/catalog/data/behavior_1k.json /tmp/activities.json
```

## Playground support

- Dual Franka offers free play, both transfer directions and historical composition. Dual Flexiv offers free play and fixed T08 rearrangement.
- Autolife offers free play and MobilePush. The archive declares 20 same-room and 20 cross-room layouts with no final reporting protocol. The bundled **partial** index currently lists two confirmed layouts. Supply a full local index as described in [runtime setup](ENVIRONMENTS.md#autolife-over-ssh). Keep task-group diagnostics out of benchmark reports.
- Benchmark exploration offers seeded LIBERO-Pro and custom RoboCasa kitchens. Three ManiSkill examples are live-only. Three historical PyBullet controllers remain available through Advanced settings.
- Manual recording is available for shared environments. Interactive instruction generation is supported on Franka Cartesian free play and transfer, and Autolife. Model access is optional for manual recording.

## Verification scope

Two reset-only Franka audits produced identical physical fingerprints. Native smoke runs covered the five Classic and sixteen Pro suite/perturbation pairs, all 48 extra RoboCasa tasks on pretrain seed 0, and repeated OpenDrawer initializations. This does not exhaust MuJoCo instances or measure task completion rates. Remote fixtures test protocol behavior. Real 5090 launches, worker switching and recovery require a connected, licensed host. Run the [reporting procedure](EXTERNAL_EVALUATION.md) in each matching installation.
